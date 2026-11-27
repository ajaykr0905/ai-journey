"""Run and verify the Day 83 gloo all-reduce benchmark on this host's CPU.

``run`` checks that torch.distributed with gloo can run here, refuses an
output that it could not write, loads the config, launches every declared
world of local processes on the loopback interface, checks every result,
verifies the sealed report and publishes it atomically. A runner injected
through ``main`` yields a report printed and verified as synthetic timing.
``verify`` recomputes a report on the CPU, optionally against the config
that it must come from, and never imports torch.

Exit codes: 0 success; 1 a report was read but failed verification; 2
usage errors, unreadable or invalid inputs, refused outputs, and runs that
failed a check, a rank, a deadline, the budget or the verification of their
own report; 3 this host cannot run torch.distributed with gloo, so ``run``
stopped before it wrote anything; 130 a SIGINT stopped the command, and if
a world ran, the launcher stopped its ranks and removed its folder first.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from .gloo_config import GlooAllreduceError, load_config
from .gloo_io import load_report, save_report
from .gloo_launch import GlooUnavailableError, require_gloo
from .gloo_report import measure_report
from .gloo_verify import GlooVerificationError
from .kernel_metal_cli import _refuse_unusable_output

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
# The shell status of a process that a SIGINT stopped: 128 + 2.
EXIT_INTERRUPTED = 130
PROG = "ai-journey-gloo-allreduce"
CLAIMS = "nccl=false gpu=false nvlink=false nvswitch=false infiniband=false"


def build_parser() -> argparse.ArgumentParser:
    """Define the ``run`` and ``verify`` commands with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Time float32 sum all-reduces with torch.distributed and gloo between "
            "local processes on this host's CPU, over the loopback interface; no "
            "NCCL, GPU, NVLink or InfiniBand is used."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="run every declared world on this host", allow_abbrev=False
    )
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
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


def _number(value: float | None, scale: float = 1.0, digits: int = 3) -> str:
    return "none" if value is None else f"{value / scale:.{digits}f}"


def _flag(value: bool | None) -> str:
    return "none" if value is None else "true" if value else "false"


def run_lines(report: dict[str, object]) -> list[str]:
    """One line for each world, size, fit and ring row of a report."""

    label = "cpu_gloo_measurement" if report["measured"] else "synthetic_timing"
    load = report["host_load"]
    lines = [
        f"{label} load_average before={_loads(load['before'])} "
        f"after={_loads(load['after'])}"
    ]
    for world in report["worlds"]:
        n = world["world_size"]
        lines.append(
            f"{label} world={n} interface={world['gloo_settings']['interface']} "
            f"elapsed_s={world['elapsed_ns'] / 1e9:.2f} "
            f"load_before={_loads(world['host_load']['before'])} "
            f"load_after={_loads(world['host_load']['after'])}"
        )
        for size in world["sizes"]:
            timing = size["timing"]
            lines.append(
                f"{label} world={n} bytes={size['bytes']} "
                f"median_us={timing['median_ns'] / 1e3:.1f} "
                f"iqr_us={timing['iqr_ns'] / 1e3:.1f} "
                f"algbw_gb_per_second={size['algbw_gb_per_second']:.3f} "
                f"busbw_gb_per_second={size['busbw_gb_per_second']:.3f}"
            )
        fit = world["fit"]
        lines.append(
            f"{label} fit world={n} a_us={fit['intercept_ns'] / 1e3:.1f} "
            f"b_ns_per_byte={fit['slope_ns_per_byte']:.4f} "
            f"max_residual={fit['max_relative_residual']:.3f} "
            f"crossover_bytes={_number(fit['crossover_bytes'], digits=0)} "
            f"ring_alpha_us={fit['ring_alpha_ns'] / 1e3:.1f} "
            f"ring_link_gb_per_second={_number(fit['ring_link_gb_per_second'])}"
        )
    for row in report["ring"]["worlds"]:
        lines.append(
            f"{label} ring world={row['world_size']} "
            f"alpha_ratio={_number(row['alpha_ratio'])} "
            f"link_ratio={_number(row['link_ratio'])} "
            f"max_abs_error={_number(row['max_abs_error'])} "
            f"agrees={_flag(row['agrees'])}"
        )
    return lines


def summary_line(prefix: str, summary: dict[str, object]) -> str:
    """The last line of a command: the digest, the counts and the claims."""

    worlds = ",".join(str(size) for size in summary["world_sizes"])
    counts = (
        f"worlds={worlds} sizes={summary['sizes']} "
        f"timed_samples={summary['timed_samples']} "
        f"checked_results={summary['checked_results']} "
        f"mismatched_results={summary['mismatched_results']} "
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
    availability: Callable[[], str] | None = None,
) -> int:
    """Run one command and return its exit code; the keywords are for tests.

    A replaced runner makes the report synthetic, never a measurement.
    """

    args = build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            config = load_config(args.config) if args.config is not None else None
            _, summary = load_report(args.report, config=config)
            print(summary_line("verified_gloo_allreduce", summary))
            return EXIT_OK
        if runner is None:
            (availability or require_gloo)()
        _refuse_unusable_output(args.output, args.config)
        config = load_config(args.config)
        report = measure_report(
            config,
            runner=runner,
            clock=clock or time.perf_counter_ns,
            load_average=load_average or os.getloadavg,
        )
        summary = save_report(
            args.output, report, config=config, protected=(args.config,)
        )
    except GlooUnavailableError as error:
        print(f"gloo-allreduce {args.command} unavailable: {error}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except GlooVerificationError as error:
        if args.command == "run":
            # The run made this report, so a refused report is a failed run.
            print(f"gloo-allreduce run failed: {error}", file=sys.stderr)
            return EXIT_INVALID
        print(f"gloo-allreduce {args.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (GlooAllreduceError, OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"gloo-allreduce {args.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    except KeyboardInterrupt:
        # A launched world stopped and reaped its ranks before this point.
        print(f"gloo-allreduce {args.command} interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    for line in run_lines(report):
        print(line)
    print(summary_line("gloo_allreduce", summary))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
