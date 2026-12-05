"""Run and verify the Day 87 serving load test on this host.

``run`` checks that torch can run on the CPU here, refuses an output that
it could not write, loads the config and picks the devices: the CPU, and
MPS when the config declares it and torch reports it. ``--require-mps``
makes MPS a runtime that the run needs. The run then serves the seeded
mix at each batch size, checks every token, verifies the sealed report and
publishes it atomically. A runner injected through ``main`` yields a
report printed and verified as synthetic timing. ``verify`` recomputes a
report on the CPU, optionally against the config that it must come from,
and never imports torch or calls ``os.getloadavg``.

Exit codes: 0 success; 1 a report was read but failed verification; 2
usage errors, unreadable or invalid inputs, refused outputs, and runs that
failed a token check, the reference lead, the budget or the verification
of their own report; 3 this host lacks torch, or MPS when the run requires
it, so ``run`` stopped before it wrote anything; 130 a SIGINT stopped the
command, and ``run`` wrote no report.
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
from .serve_load_bench import ServeLoadUnavailableError, device_status, select_devices
from .serve_load_config import ServeLoadError, load_config
from .serve_load_io import load_report, save_report
from .serve_load_report import measure_report
from .serve_load_verify import ServeLoadVerificationError

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
# The shell status of a process that a SIGINT stopped: 128 + 2.
EXIT_INTERRUPTED = 130
PROG = "ai-journey-serve-load"
CLAIMS = "vllm=false cuda=false nvidia_gpu=false cloud_instance=false"


def build_parser() -> argparse.ArgumentParser:
    """Define the ``run`` and ``verify`` commands with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Load-test the batched KV-cache decode loop of this repository in "
            "one process on this host, on the CPU and on MPS when available; no "
            "vLLM, HTTP server, CUDA or cloud instance is used."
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


def _ms(value: int) -> str:
    return f"{value / 1e6:.3f}"


def run_lines(report: dict[str, object]) -> list[str]:
    """One line for each side and each cost row of a report."""

    label = "serve_load_measurement" if report["measured"] else "synthetic_timing"
    load = report["host_load"]
    lines = [
        f"{label} load_average before={_loads(load['before'])} "
        f"after={_loads(load['after'])} "
        f"reference_min_lead={report['reference']['min_lead']:.6g}"
    ]
    for side in report["sides"]:
        passes = side["passes"]
        lines.append(
            f"{label} side={side['side']} "
            f"ttft_ms_median={_ms(side['ttft']['median_ns'])} "
            f"ttft_ms_p90={_ms(side['ttft']['p90_ns'])} "
            f"tpot_ms_median={_ms(side['tpot']['median_ns'])} "
            f"tpot_ms_p90={_ms(side['tpot']['p90_ns'])} "
            f"e2e_ms_median={_ms(side['e2e']['median_ns'])} "
            f"e2e_ms_p90={_ms(side['e2e']['p90_ns'])} "
            f"tokens_per_second={side['output_tokens_per_second']:.1f} "
            f"load_first_pass={_loads(passes[0]['load_before'])} "
            f"load_last_pass={_loads(passes[-1]['load_after'])}"
        )
    for row in report["costs"]["rows"]:
        lines.append(
            f"{label} cost price={row['price']} side={row['side']} "
            f"declared_usd_per_hour={row['usd_per_hour']} "
            f"usd_per_million_output_tokens="
            f"{row['usd_per_million_output_tokens']:.4f} host_is_not_instance=true"
        )
    return lines


def summary_line(prefix: str, summary: dict[str, object]) -> str:
    """The last line of a command: the digest, the counts and the claims."""

    skipped = ",".join(f"{key}:{value}" for key, value in summary["skipped"].items())
    counts = (
        f"devices={','.join(summary['devices'])} skipped={skipped or 'none'} "
        f"timed_passes={summary['timed_passes']} "
        f"checked_passes={summary['checked_passes']} "
        f"mismatched_passes={summary['mismatched_passes']} "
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
    measurement.
    """

    args = build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            config = load_config(args.config) if args.config is not None else None
            _, summary = load_report(args.report, config=config)
            print(summary_line("verified_serve_load", summary))
            return EXIT_OK
        reason = device_status("cpu", importer)
        if reason is not None:
            raise ServeLoadUnavailableError(f"the CPU side cannot run: {reason}")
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
    except ServeLoadUnavailableError as error:
        print(f"serve-load {args.command} unavailable: {error}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except ServeLoadVerificationError as error:
        if args.command == "run":
            # The run made this report, so a refused report is a failed run.
            print(f"serve-load run failed: {error}", file=sys.stderr)
            return EXIT_INVALID
        print(f"serve-load {args.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (ServeLoadError, OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"serve-load {args.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    except KeyboardInterrupt:
        print(f"serve-load {args.command} interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    for line in run_lines(report):
        print(line)
    print(summary_line("serve_load", summary))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
