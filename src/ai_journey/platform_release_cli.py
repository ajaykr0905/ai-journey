"""Check the release of Project 3, the inference platform, from one command line.

``gates`` reads the definition of done and checks each evidence item of the
ten conditions in a git checkout. It prints one line for each condition, one
line for each missing item and a summary line.

Exit codes: 0 success; 1 an evidence item is missing; 2 usage errors and
unreadable or invalid inputs; 3 this host lacks git, or the root is not the
top directory of a git work tree, so the check did not run; 130 a SIGINT
stopped the command.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .platform_release_gates import (
    GitRunner,
    check_gates,
    gate_lines,
    load_definition,
    run_git,
    tracked_files,
)
from .platform_release_io import PlatformReleaseUnavailableError

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
# The shell status of a process that a SIGINT stopped: 128 + 2.
EXIT_INTERRUPTED = 130
PROG = "ai-journey-platform"


def build_parser() -> argparse.ArgumentParser:
    """Define the commands, with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Check the definition of done of Project 3, the inference platform, "
            "against the tracked files and CI jobs of a git checkout. No GPU, "
            "vLLM, SGLang or network takes part."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    gates = commands.add_parser(
        "gates",
        help="check the evidence of the ten definition-of-done conditions",
        allow_abbrev=False,
    )
    gates.add_argument("--config", type=Path, required=True)
    gates.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="the top directory of the git checkout (default: the current one)",
    )
    return parser


def _gates(arguments: argparse.Namespace, git_runner: GitRunner) -> tuple[list, bool]:
    definition = load_definition(arguments.config)
    root = arguments.root
    results = check_gates(definition, root, tracked_files(root, runner=git_runner))
    return gate_lines(results), all(result.holds for result in results)


def main(argv: Sequence[str] | None = None, *, git_runner: GitRunner = run_git) -> int:
    """Run one command and return its exit code; the keyword is for tests."""

    arguments = build_parser().parse_args(argv)
    try:
        lines, passed = _gates(arguments, git_runner)
    except PlatformReleaseUnavailableError as error:
        print(f"platform {arguments.command} unavailable: {error}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except (OSError, TypeError, ValueError) as error:
        print(f"platform {arguments.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    except KeyboardInterrupt:
        print(f"platform {arguments.command} interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    for line in lines:
        print(line)
    if not passed:
        print(
            f"platform {arguments.command} rejected: an evidence item is missing",
            file=sys.stderr,
        )
        return EXIT_REJECTED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
