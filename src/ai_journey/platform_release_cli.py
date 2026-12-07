"""Check, audit and verify the release of Project 3, the inference platform.

``gates`` reads the definition of done and checks each evidence item of the
ten conditions in a git checkout. It prints one line for each condition, one
line for each missing item and a summary line.

``audit`` builds the wheel of HEAD, installs it in a new venv with numpy
only and runs each component step of the audit plan there. It prints one
line for each step, writes ``platform-audit.json`` into the output
directory, verifies that file and prints a summary line.

``verify`` checks a report file against the audit plan, with no new run.

``demo`` runs the Day 70 serving and worker recoveries and the Day 73
telemetry exports in some seconds, verifies each and prints 11 lines. When
torch is importable, it also runs the tiny CPU config of the Day 89 radix
prefix reuse lab.

Exit codes: 0 success; 1 an evidence item is missing, or an audit step, a
demo component or a verification failed; 2 usage errors and unreadable or
invalid inputs; 3 the command did not run, because git is not on PATH, a
git command did not finish in time, the root is not the top directory of a
git work tree, ``git ls-files`` failed, or the Python lacks the ``build`` or
``setuptools`` package, ``ensurepip`` or the tarfile data filter; 130 a
SIGINT stopped the command.
``docs/inference-platform-release.md`` shows each command and its output.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .kernel_launch_io import write_atomic
from .platform_release_audit import ProcessRunner, run_audit, run_process
from .platform_release_config import read_config
from .platform_release_gates import (
    GitRunner,
    check_gates,
    gate_lines,
    load_definition,
    run_git,
    tracked_files,
)
from .platform_release_io import (
    PlatformReleaseUnavailableError,
    PlatformReleaseVerificationError,
)
from .platform_release_verify import (
    load_report,
    report_bytes,
    verified_line,
    verify_report,
)

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
# The shell status of a process that a SIGINT stopped: 128 + 2.
EXIT_INTERRUPTED = 130
PROG = "ai-journey-platform"
REPORT_NAME = "platform-audit.json"


class Rejected(Exception):
    """A command ran, and its result did not pass."""


def build_parser() -> argparse.ArgumentParser:
    """Define the commands, with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Check the definition of done of Project 3, the inference platform, "
            "and audit its components in a new virtual environment. Each step "
            "runs on the CPU of this host. No GPU, vLLM or SGLang takes part."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    root_help = "the top directory of the git checkout (default: the current one)"
    gates = commands.add_parser(
        "gates",
        help="check the evidence of the ten definition-of-done conditions",
        allow_abbrev=False,
    )
    gates.add_argument("--config", type=Path, required=True)
    gates.add_argument("--root", type=Path, default=Path("."), help=root_help)
    audit = commands.add_parser(
        "audit",
        help="build, install and run the platform components in a new venv",
        allow_abbrev=False,
    )
    audit.add_argument("--config", type=Path, required=True)
    audit.add_argument(
        "--output",
        type=Path,
        required=True,
        help="a new or empty directory outside the repository",
    )
    audit.add_argument(
        "--find-links",
        type=Path,
        default=None,
        help="a wheelhouse with a numpy wheel; pip then uses no index",
    )
    audit.add_argument("--root", type=Path, default=Path("."), help=root_help)
    verify = commands.add_parser(
        "verify",
        help="verify an audit report against the audit plan, with no new run",
        allow_abbrev=False,
    )
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--config", type=Path, required=True)
    demo = commands.add_parser(
        "demo",
        help="kill and restart a local server, export telemetry and verify both",
        allow_abbrev=False,
    )
    demo.add_argument(
        "--output",
        type=Path,
        required=True,
        help="a new or empty directory outside the repository",
    )
    demo.add_argument("--root", type=Path, default=Path("."), help=root_help)
    return parser


def _gates(arguments: argparse.Namespace, git_runner: GitRunner) -> list[str]:
    definition = load_definition(arguments.config)
    root = arguments.root
    results = check_gates(definition, root, tracked_files(root, runner=git_runner))
    for line in gate_lines(results):
        print(line)
    if not all(result.holds for result in results):
        raise Rejected("an evidence item is missing")
    return []


def step_line(record: Mapping) -> str:
    """The progress line of one audit step."""

    code = "none" if record["exit_code"] is None else record["exit_code"]
    seconds = "none" if record["elapsed_seconds"] is None else record["elapsed_seconds"]
    line = (
        f"step id={record['id']} status={record['status']} exit={code} "
        f"seconds={seconds}"
    )
    if record["reason"] is not None:
        line += f" reason='{record['reason']}'"
    return line


def audit_line(report: Mapping, path: Path) -> str:
    """The summary line of one audit."""

    summary = report["summary"]
    wheel = report["wheel"]
    return (
        f"platform_audit={report['report_sha256']} steps={summary['steps']} "
        f"passed={summary['passed']} failed={summary['failed']} "
        f"skipped={summary['skipped']} "
        f"pinned_seals={summary['pinned_seals_matched']}/{summary['pinned_seals']} "
        f"isolated={str(summary['isolated']).lower()} "
        f"wheel_sha256={wheel['sha256'] if wheel else 'none'} report={path}"
    )


def _audit(
    arguments: argparse.Namespace, git_runner: GitRunner, process_runner: ProcessRunner
) -> list[str]:
    _, config = read_config(arguments.config)
    output = arguments.output
    report = run_audit(
        config,
        output,
        root=arguments.root,
        find_links=arguments.find_links,
        runner=process_runner,
        git_runner=git_runner,
        on_step=lambda record: print(step_line(record), flush=True),
    )
    path = output / REPORT_NAME
    write_atomic(path, report_bytes(report))
    print(audit_line(report, path))
    payload, written = load_report(path)
    verify_report(written, config, payload=payload)
    return []


def _verify(arguments: argparse.Namespace) -> list[str]:
    _, config = read_config(arguments.config)
    payload, report = load_report(arguments.report)
    return [verified_line(verify_report(report, config, payload=payload))]


def main(
    argv: Sequence[str] | None = None,
    *,
    git_runner: GitRunner = run_git,
    process_runner: ProcessRunner = run_process,
    find_spec: Callable[[str], object] = importlib.util.find_spec,
) -> int:
    """Run one command and return its exit code; the keywords are for tests."""

    arguments = build_parser().parse_args(argv)
    command = arguments.command
    try:
        if command == "gates":
            lines = _gates(arguments, git_runner)
        elif command == "audit":
            lines = _audit(arguments, git_runner, process_runner)
        elif command == "verify":
            lines = _verify(arguments)
        else:
            # The demo loads the serving, recovery and telemetry code, so only
            # this command imports it.
            from .platform_release_demo import run_demo

            lines = run_demo(arguments.output, root=arguments.root, find_spec=find_spec)
    except (Rejected, PlatformReleaseVerificationError) as error:
        print(f"platform {command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except PlatformReleaseUnavailableError as error:
        print(f"platform {command} unavailable: {error}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except (OSError, TypeError, ValueError) as error:
        print(f"platform {command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    except KeyboardInterrupt:
        print(f"platform {command} interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    for line in lines:
        print(line)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
