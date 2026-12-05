"""Run and verify the Day 89 prefix KV reuse lab on this host.

``run`` checks that torch can run on the CPU here and that the host can
report its load averages, refuses an output that it could not write, loads
the config and picks the devices: the CPU, and MPS when the config declares
it and torch reports it. ``--require-mps`` makes MPS a runtime that the run
needs. The run then serves each workload in each mode at each batch size,
checks every token and every plan, verifies the sealed report and
publishes it atomically. A runner injected through ``main`` yields a report
printed and verified as synthetic timing. ``verify`` recomputes a report on
the CPU, optionally against the config that it must come from, and never
imports torch or calls ``os.getloadavg``.

Exit codes: 0 success; 1 a report was read but failed verification; 2
usage errors, unreadable or invalid inputs, refused outputs, and runs that
failed a token or plan check, a reference lead, the budget or the
verification of their own report; 3 this host lacks torch, the load
averages, or MPS when the run requires it, so ``run`` stopped before it
wrote anything; 130 a SIGINT stopped the command, and ``run`` wrote no
report.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path

from .kernel_metal_cli import _refuse_unusable_output
from .radix_serve_bench import RadixServeUnavailableError, select_devices
from .radix_serve_config import RadixServeError, load_config
from .radix_serve_io import load_report, save_report
from .radix_serve_report import measure_report
from .radix_serve_verify import RadixServeVerificationError
from .serve_load_bench import device_status

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
# The shell status of a process that a SIGINT stopped: 128 + 2.
EXIT_INTERRUPTED = 130
PROG = "ai-journey-radix-serve"
CLAIMS = "sglang=false vllm=false cuda=false nvidia_gpu=false cloud_instance=false"


def build_parser() -> argparse.ArgumentParser:
    """Define the ``run`` and ``verify`` commands with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Time prefix KV reuse through a radix tree on the batched decode loop "
            "of this repository, in one process on this host, on the CPU and on "
            "MPS when available; no SGLang, vLLM, HTTP server, CUDA or cloud "
            "instance is used."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="run every declared side on this host", allow_abbrev=False
    )
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument(
        "--require-mps",
        action="store_true",
        help="exit 3 before writing anything when MPS cannot run",
    )
    verify = commands.add_parser(
        "verify",
        help="recompute a sealed report on the CPU, without torch",
        allow_abbrev=False,
    )
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--config", type=Path)
    return parser


def _loads(values: list[float]) -> str:
    return ",".join(f"{value:.2f}" for value in values)


def _ms(value: float) -> str:
    return f"{value / 1e6:.3f}"


def run_lines(report: dict[str, object]) -> list[str]:
    """One line for each side and each fit of a report."""

    label = "radix_serve_measurement" if report["measured"] else "synthetic_timing"
    load = report["host_load"]
    leads = ",".join(f"{item['min_lead']:.3g}" for item in report["workloads"])
    lines = [
        f"{label} load_average before={_loads(load['before'])} "
        f"after={_loads(load['after'])} reference_min_leads={leads}"
    ]
    for side in report["sides"]:
        passes = side["passes"]
        lines.append(
            f"{label} side={side['side']} hit_rate={side['hit_rate']:.3f} "
            f"hit_tokens={side['plan']['hit_tokens']} "
            f"ttft_ms_median={_ms(side['ttft']['median_ns'])} "
            f"ttft_ms_p90={_ms(side['ttft']['p90_ns'])} "
            f"ttft_ms_iqr={_ms(side['ttft']['iqr_ns'])} "
            f"tpot_ms_median={_ms(side['tpot']['median_ns'])} "
            f"tpot_ms_p90={_ms(side['tpot']['p90_ns'])} "
            f"tokens_per_second={side['output_tokens_per_second']:.1f} "
            f"tree_peak_bytes={side['kv']['tree_peak_bytes']} "
            f"load_first_pass={_loads(passes[0]['load_before'])} "
            f"load_last_pass={_loads(passes[-1]['load_after'])}"
        )
    for fit in report["fits"]:
        lines.append(
            f"{label} fit device={fit['device']} batch_size={fit['batch_size']} "
            f"ns_per_prefill_token={fit['slope_ns_per_token']:.1f} "
            f"intercept_ms={_ms(fit['intercept_ns'])} "
            f"r_squared={fit['r_squared']:.3f}"
        )
    return lines


def summary_line(prefix: str, summary: dict[str, object]) -> str:
    """The last line of a command: the digest, the counts and the claims."""

    skipped = ",".join(f"{key}:{value}" for key, value in summary["skipped"].items())
    counts = (
        f"devices={','.join(summary['devices'])} skipped={skipped or 'none'} "
        f"timed_passes={summary['timed_passes']} "
        f"checked_passes={summary['checked_passes']} "
        f"checked_sequences={summary['checked_sequences']} "
        f"mismatched_sequences={summary['mismatched_sequences']} "
        f"scope={summary['scope']} "
        f"load_before={_loads(summary['load_average_before'])} "
        f"load_after={_loads(summary['load_average_after'])}"
    )
    if summary["measured"]:
        return f"{prefix}_measurement={summary['report_sha256']} {counts} {CLAIMS}"
    return (
        f"{prefix}_synthetic_timing={summary['report_sha256']} {counts} "
        f"measured=false {CLAIMS}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Callable[..., object] | None = None,
    clock: Callable[[], int] | None = None,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
    importer: Callable[[str], object] = import_module,
) -> int:
    """Run one command and return its exit code; the keywords are for tests.

    A replaced runner or clock makes the report synthetic, never a
    measurement. A replaced load reader needs a replaced runner or clock
    too. Without one, ``run`` exits 2 before the bench starts.
    """

    args = build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            config = load_config(args.config) if args.config is not None else None
            _, summary = load_report(args.report, config=config)
            print(summary_line("verified_radix_serve", summary))
            return EXIT_OK
        reason = device_status("cpu", importer)
        if reason is not None:
            raise RadixServeUnavailableError(f"the CPU side cannot run: {reason}")
        if load_average is None and not hasattr(os, "getloadavg"):
            # The report helpers read os.getloadavg when they load, so a host
            # without it cannot record the load of a timed pass.
            raise RadixServeUnavailableError(
                "this host has no os.getloadavg, so the run cannot record its load"
            )
        _refuse_unusable_output(args.output, args.config)
        config = load_config(args.config)
        devices, skipped = select_devices(
            config, require_mps=args.require_mps, importer=importer
        )
        report = measure_report(
            config,
            devices=devices,
            skipped=skipped,
            runner=runner,
            clock=clock or time.perf_counter_ns,
            load_average=load_average or os.getloadavg,
        )
        summary = save_report(
            args.output, report, config=config, protected=(args.config,)
        )
    except RadixServeUnavailableError as error:
        print(f"radix-serve {args.command} unavailable: {error}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except RadixServeVerificationError as error:
        if args.command == "run":
            # The run made this report, so a refused report is a failed run.
            print(f"radix-serve run failed: {error}", file=sys.stderr)
            return EXIT_INVALID
        print(f"radix-serve {args.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (RadixServeError, OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"radix-serve {args.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    except KeyboardInterrupt:
        print(f"radix-serve {args.command} interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    for line in run_lines(report):
        print(line)
    print(summary_line("radix_serve", summary))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
