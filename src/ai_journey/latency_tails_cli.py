"""Report, plan and verify the tail latency of a recorded serving run.

``report`` reads the config and its source report, rebuilds the request
latencies, and prints one line for each side and metric, the p99 plan line
and the seal. With ``--output``, it checks the report with the independent
verifier and writes it atomically, never over the config or the source.

``plan`` prints the sample counts of the plan grid. ``verify`` rebuilds a
report from its config and source with code of its own.

The source path in the config is relative to ``--root``. By default, the
root is the parent of the folder of the config, so the repository config
works from any working directory.

Exit codes: 0 success; 1 a report failed its check; 2 usage errors and
unreadable, invalid or refused inputs and outputs. No command here needs a
GPU, torch or a network, so this lab never returns 3. An interrupt gives
130.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .kernel_launch_io import (
    canonical_json_bytes,
    loads_strict,
    read_bounded,
    write_atomic,
)
from .kernel_launch_plan import KernelLaunchError
from .kernel_metal_cli import _refuse_unusable_output
from .kernel_metal_geometry import KernelMetalError
from .latency_tails_config import LatencyTailsConfig, load_config
from .latency_tails_quantiles import LatencyTailsError
from .latency_tails_report import SOURCE_LIMIT, sealed_report, summary_lines
from .latency_tails_verify import LatencyTailsVerificationError, verify_report

PROG = "ai-journey-latency-tails"
EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
EXIT_INTERRUPTED = 130
REPORT_LIMIT = 4 * 1024 * 1024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Tail latency of the recorded Day 87 serve-load run: nearest-rank "
            "percentiles, distribution-free intervals and a sample-count plan."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("report", "print the tails and optionally write the sealed report"),
        ("plan", "print the sample counts of the plan grid"),
        ("verify", "rebuild a report from its config and source"),
    ):
        command = commands.add_parser(name, help=text, allow_abbrev=False)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--root", type=Path)
        if name == "report":
            command.add_argument("--output", type=Path)
        if name == "verify":
            command.add_argument("--report", type=Path, required=True)
    return parser


def _source(
    config: LatencyTailsConfig, config_path: Path, root: Path | None
) -> tuple[Path, bytes]:
    base = root if root is not None else config_path.resolve().parent.parent
    path = base / config.source_path
    return path, read_bounded(path, limit=SOURCE_LIMIT, label="source report")


def _report(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.output is not None:
        _refuse_unusable_output(args.output, args.config)
    source_path, payload = _source(config, args.config, args.root)
    report = sealed_report(config, payload)
    for line in summary_lines(report):
        print(line)
    if args.output is not None:
        verify_report(report, payload, config=config)
        write_atomic(
            args.output,
            canonical_json_bytes(report) + b"\n",
            protected=(args.config, source_path),
        )
    return EXIT_OK


def _plan(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _, payload = _source(config, args.config, args.root)
    report = sealed_report(config, payload)
    for row in report["plan"]:
        print(
            f"plan p{row['percentile']} level={row['level']} below_maximum={row['below_maximum']} "
            f"with_interval={row['with_interval']} passes={row['passes']}"
        )
    return EXIT_OK


def _verify(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _, payload = _source(config, args.config, args.root)
    data = read_bounded(args.report, limit=REPORT_LIMIT, label="report")
    try:
        report = loads_strict(data, label="report")
    except KernelLaunchError as error:
        raise LatencyTailsVerificationError(str(error)) from error
    summary = verify_report(report, payload, config=config)
    if data != canonical_json_bytes(report) + b"\n":
        raise LatencyTailsVerificationError("the report file is not canonical JSON")
    print(
        f"verified_latency_tails={summary['report_sha256']} sides={summary['sides']} "
        f"tails={summary['tails']} maximum={summary['maximum']} no_interval={summary['no_interval']}"
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"report": _report, "plan": _plan, "verify": _verify}[args.command](args)
    except LatencyTailsVerificationError as error:
        print(f"{PROG} {args.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED if args.command == "verify" else EXIT_INVALID
    except (
        LatencyTailsError,
        KernelLaunchError,
        KernelMetalError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        print(f"{PROG} {args.command} invalid: {error}", file=sys.stderr)
        return EXIT_INVALID
    except KeyboardInterrupt:
        print(f"{PROG} {args.command} interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    raise SystemExit(main())
