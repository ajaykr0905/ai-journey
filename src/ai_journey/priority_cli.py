"""Report and verify a priority classes model of the Day 87 service times.

``report`` reads the config and its source report. For each load and each
interactive share, it sends the open-loop arrivals of two request classes
to one central queue in front of identical replicas, with the FIFO policy,
the strict priority of the interactive class and the weighted fair policy
for each weight. It prints an interactive line, a batch line and a
conservation line for each row, then the seal. With ``--output``, it first
checks the report with the independent verifier and writes it atomically,
never over the config or the source. ``verify`` rebuilds a report from its
config and source with code of its own.

The source path in the config is relative to ``--root``. By default, the
root is the parent of the folder of the config.

Exit codes: 0 success; 1 a report failed its check; 2 usage errors and
unreadable, invalid or refused inputs and outputs; 130 an interrupt.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .dispatch_draws import DispatchError
from .dispatch_services import SOURCE_LIMIT
from .kernel_launch_io import (
    canonical_json_bytes,
    loads_strict,
    read_bounded,
    write_atomic,
)
from .kernel_launch_plan import KernelLaunchError
from .priority_config import PriorityConfig, load_config
from .priority_report import sealed_report, summary_lines
from .priority_verify import PriorityVerificationError, verify_report

PROG = "ai-journey-priority"
EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_INTERRUPTED = 130
REPORT_LIMIT = 4 * 1024 * 1024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Open-loop arrivals of an interactive class and a batch class sent "
            "with the recorded Day 87 service times to one central queue in "
            "front of identical replicas. It gives the mean and p99 wait of "
            "each class under the fifo, strict and weighted policies, for each "
            "load and interactive share, and checks the conservation law of "
            "the load-weighted mean wait. No policy preempts a request, and "
            "the service time does not depend on the class."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("report", "print each row and optionally write the sealed report"),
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
    config: PriorityConfig, config_path: Path, root: Path | None
) -> tuple[Path, bytes]:
    base = root if root is not None else config_path.resolve().parent.parent
    path = base / config.source_path
    return path, read_bounded(path, limit=SOURCE_LIMIT, label="source report")


def _report(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    source_path, payload = _source(config, args.config, args.root)
    report = sealed_report(config, payload)
    if args.output is not None:
        verify_report(report, payload, config=config)
        write_atomic(
            args.output,
            canonical_json_bytes(report) + b"\n",
            protected=(args.config, source_path),
        )
    for line in summary_lines(report):
        print(line)
    return EXIT_OK


def _verify(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _, payload = _source(config, args.config, args.root)
    data = read_bounded(args.report, limit=REPORT_LIMIT, label="report")
    try:
        report = loads_strict(data, label="report")
    except KernelLaunchError as error:
        raise PriorityVerificationError(str(error)) from error
    summary = verify_report(report, payload, config=config)
    if data != canonical_json_bytes(report) + b"\n":
        raise PriorityVerificationError("the report file is not canonical JSON")
    print(
        f"verified_priority={summary['report_sha256']} rows={summary['rows']} "
        f"requests={summary['requests']} shares={summary['shares']} "
        f"policies={summary['policies']} conserved={summary['conserved']}"
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"report": _report, "verify": _verify}[args.command](args)
    except PriorityVerificationError as error:
        print(f"{PROG} {args.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED if args.command == "verify" else EXIT_INVALID
    except (DispatchError, KernelLaunchError, OSError, TypeError, ValueError) as error:
        print(f"{PROG} {args.command} invalid: {error}", file=sys.stderr)
        return EXIT_INVALID
    except KeyboardInterrupt:
        print(f"{PROG} {args.command} interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    raise SystemExit(main())
