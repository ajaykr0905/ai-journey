"""Report and verify an autoscaling model of the Day 87 service times.

``report`` reads the config and its source report. It draws open-loop
arrivals whose offered load steps up and later steps down, and it sends
them to each static fleet and to each autoscaler with each warm-up delay.
It prints one line for each row, with the mean and p99 sojourn time, the
p99 in the window after the step up, the cost in replica-seconds and the
count of scale events, then the seal. With ``--output``, it
first checks the report with the independent verifier and writes it
atomically, never over the config or the source. ``verify`` rebuilds a report from its config and
source with code of its own.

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
from .scale_config import ScaleConfig, load_config
from .scale_report import sealed_report, summary_lines
from .scale_verify import ScaleVerificationError, verify_report

PROG = "ai-journey-scale"
EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_INTERRUPTED = 130
REPORT_LIMIT = 4 * 1024 * 1024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Open-loop arrivals sent with the recorded Day 87 service times to "
            "one central FIFO queue in front of a fleet, while the offered load "
            "steps up and later steps down. It compares a static fleet sized for "
            "the mean, a static fleet sized for the peak and autoscalers that "
            "check the queue per replica or the busy fraction at a fixed "
            "interval, with a cooldown, and add or remove one replica between a "
            "min and a max. A new replica serves only after its warm-up delay. "
            "It gives the mean and p99 sojourn time, the p99 after the step up, "
            "the replica-seconds and the scale events of each fleet."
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
    config: ScaleConfig, config_path: Path, root: Path | None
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
        raise ScaleVerificationError(str(error)) from error
    summary = verify_report(report, payload, config=config)
    if data != canonical_json_bytes(report) + b"\n":
        raise ScaleVerificationError("the report file is not canonical JSON")
    print(
        f"verified_scale={summary['report_sha256']} rows={summary['rows']} "
        f"requests={summary['requests']} static={summary['static']} "
        f"autoscalers={summary['autoscalers']} warmups={summary['warmups']}"
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"report": _report, "verify": _verify}[args.command](args)
    except ScaleVerificationError as error:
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
