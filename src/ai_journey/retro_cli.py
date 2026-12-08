"""Build and verify the sealed 90-day ledger from one command line.

``ledger`` refuses an output that it could not write before any work. It
loads the config and reads the git objects of the commit that the config
pins, in the repository that holds the config file. It builds the sealed
report, verifies it with the independent verifier and writes it
atomically, never over the config. It prints one line for each part of the
ledger, and the last line names the seal.

``verify`` reads a report, binds it to the config file and recomputes
every part from the same repository with the independent verifier.

Exit codes: 0 success; 1 a report was read but failed verification; 2
usage errors, unreadable or invalid inputs, refused outputs and a ledger
that failed its own verification; 3 this host cannot give the facts: git
is missing, the config is outside a git repository, the clone lacks the
pinned commit or cuts its history, as a shallow clone does, or the clone
lacks a tree or a blob of that commit, as a partial clone does; 130 a
SIGINT stopped the command. With exit 1, 2, 3 or 130, ``ledger`` wrote no
report.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from .kernel_launch_io import canonical_json_bytes, write_atomic
from .paged_kv_cli import _refuse_unusable_output
from .retro_config import load_config
from .retro_git import RetroUnavailableError, open_repository
from .retro_report import DIGEST_FIELD, build_report, seal_report
from .retro_verify import RetroVerificationError, load_report, verify_report

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
# The shell status of a process that a SIGINT stopped: 128 + 2.
EXIT_INTERRUPTED = 130
PROG = "ai-journey-retro"
MAX_LINE = 82


def build_parser() -> argparse.ArgumentParser:
    """Define the ``ledger`` and ``verify`` commands with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Count the facts of the 90-day plan from the git objects of the commit "
            "that a config pins: commits per day, the PROGRESS and Daily map rows, "
            "the pull requests of Days 71 to 89, the head counts and the open "
            "README items. Write them as a sealed report and verify it."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ledger = commands.add_parser(
        "ledger", help="build, verify and write the sealed report", allow_abbrev=False
    )
    ledger.add_argument("--config", type=Path, required=True)
    ledger.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser(
        "verify",
        help="recompute a sealed report from the repository of the config",
        allow_abbrev=False,
    )
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--config", type=Path, required=True)
    return parser


def _text(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return ",".join(str(item) for item in value) or "-"
    return str(value)


def _packed(prefix: str, items: Iterable[tuple[str, object]]) -> list[str]:
    """Pack ``key=value`` items after a prefix into lines of at most 82 columns."""

    lines: list[str] = []
    line = prefix
    for key, value in items:
        item = f"{key}={_text(value)}"
        if line != prefix and len(line) + 1 + len(item) > MAX_LINE:
            lines.append(line)
            line = prefix
        line = f"{line} {item}"
    if line != prefix:
        lines.append(line)
    return lines


def report_lines(report: Mapping[str, object]) -> list[str]:
    """Return the lines that state the main facts of a sealed report."""

    commit = report["commit"]
    summary = report["summary"]
    rows = report["rows"]
    head = report["head"]
    pulls = report["pull_requests"]
    plan = report["days"]
    lines = _packed(
        "retro commit",
        (
            ("sha", commit["sha"][:12]),
            ("tree", commit["tree"][:12]),
            ("date", commit["date"]),
            ("day", commit["day"]),
        ),
    )
    lines += _packed(
        "retro history",
        (
            (name, summary[name])
            for name in (
                "commits",
                "non_merge_commits",
                "merge_commits",
                "pull_request_merges",
                "first_commit_date",
                "first_commit_day",
                "dates_with_commits",
            )
        ),
    )
    lines += _packed(
        "retro plan",
        (
            ("day_0", plan[0]["date"]),
            (f"day_{plan[-1]['day']}", plan[-1]["date"]),
            ("days_without_commits", summary["curriculum_days_without_commits"]),
            ("commits_in_plan", summary["commits_in_curriculum"]),
            ("commits_after_plan", summary["commits_after_curriculum"]),
        ),
    )
    lines += _packed(
        "retro rows",
        (
            ("both", summary["days_with_both_rows"]),
            ("progress_only", summary["days_with_progress_row_only"]),
            ("daily_map_only", summary["days_with_daily_map_row_only"]),
            ("neither", summary["days_with_neither_row"]),
            ("progress_last_day", rows["progress_last_day"]),
            ("daily_map_last_day", rows["daily_map_last_day"]),
        ),
    )
    for phase in report["phases"]:
        lines += _packed(
            f"retro phase {phase['key']}",
            (
                ("days", f"{phase['first_day']}-{phase['last_day']}"),
                ("commits", phase["commits"]),
                ("both", phase["both"]),
                ("neither", phase["neither"]),
            ),
        )
    lines += _packed(
        "retro pulls",
        (
            ("days", f"{pulls['first_day']}-{pulls['last_day']}"),
            ("with_branch_pr", summary["pull_request_days_with_branch_pr"]),
            ("reached_main_late", summary["pull_request_days_reached_main_late"]),
            ("most_days_behind", summary["most_days_behind"]),
        ),
    )
    for day in pulls["days"]:
        lines += _packed(
            "retro pull",
            (
                ("day", day["day"]),
                ("date", day["date"]),
                ("prs", day["branch_prs"]),
                ("reached_main", day["reached_main_on"]),
                ("behind", day["days_behind"]),
            ),
        )
    lines += _packed(
        "retro head",
        (("files", head["tracked_files"]), *head["files"].items()),
    )
    lines += _packed(
        "retro head",
        (("ci_jobs", head["ci_jobs"]), ("console_scripts", head["console_scripts"])),
    )
    lines += _packed("retro readiness", head["readiness_entries"].items())
    lines += _packed(
        "retro gaps",
        (
            ("sentences", summary["open_gap_sentences"]),
            ("sections", summary["open_gap_sections"]),
        ),
    )
    boundary = report["evidence_boundary"]
    lines += _packed(
        "retro boundary",
        ((key, value) for key, value in sorted(boundary.items()) if key != "statement"),
    )
    return lines


def _ledger(arguments: argparse.Namespace) -> list[str]:
    # Refuse a bad output before any work, then write only a verified report.
    _refuse_unusable_output(arguments.output, arguments.config)
    config = load_config(arguments.config)
    start = arguments.config.parent
    report = seal_report(build_report(config, open_repository(start, config.commit)))
    verify_report(report, config=config, start=start)
    write_atomic(
        arguments.output,
        canonical_json_bytes(report) + b"\n",
        protected=(arguments.config,),
    )
    return [*report_lines(report), f"retro_ledger={report[DIGEST_FIELD]}"]


def _verified(arguments: argparse.Namespace) -> list[str]:
    config = load_config(arguments.config)
    report = load_report(arguments.report, config=config, start=arguments.config.parent)
    return [*report_lines(report), f"retro_verified={report[DIGEST_FIELD]}"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit code."""

    arguments = build_parser().parse_args(argv)
    command = arguments.command
    try:
        lines = _ledger(arguments) if command == "ledger" else _verified(arguments)
    except RetroUnavailableError as error:
        print(f"retro {command} unavailable: {error}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except RetroVerificationError as error:
        if command == "ledger":
            # The command made this report, so a refused report is a failed run.
            print(f"retro ledger failed: {error}", file=sys.stderr)
            return EXIT_INVALID
        print(f"retro verify rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (OSError, TypeError, ValueError) as error:
        print(f"retro {command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    except KeyboardInterrupt:
        print(f"retro {command} interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    for line in lines:
        print(line)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
