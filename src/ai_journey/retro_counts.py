"""Count the files, CI jobs, console scripts and readiness entries at the pin.

Every count reads the tree or the blobs of the pinned commit, never the
working tree:

* a file count takes the blobs directly in one directory whose names start
  with a prefix and end with a suffix. Blobs in subdirectories do not count;
* the CI job count reads the workflow as text. The jobs block starts at the
  line ``jobs:`` and ends at the next key in column 0. Each line in the
  block that has an indent of exactly two spaces must be a job key alone on
  its line, or a comment;
* the console script count reads ``[project.scripts]`` of pyproject.toml
  with tomllib;
* the readiness count reads the readiness file as strict JSON. It must be an
  object of lists, and the count of each list is its length.

The counts state what the pinned tree holds. They do not state that a file
works or that a CI job passed.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict
from .retro_config import FileCount, RetroConfig, RetroError, require
from .retro_git import PinnedRepository, TreeEntry

JOBS_LINE = "jobs:"
_JOB = re.compile(r"  ([A-Za-z0-9_-]{1,100}):[ \t]*")


def file_count(entries: Iterable[TreeEntry], rule: FileCount) -> int:
    """Count the blobs directly in ``rule.directory`` that match the affixes."""

    require(type(rule) is FileCount, "rule must be FileCount")
    count = 0
    for entry in entries:
        directory, _, name = entry.path.rpartition("/")
        if (
            directory == rule.directory
            and name.startswith(rule.prefix)
            and name.endswith(rule.suffix)
        ):
            count += 1
    return count


def ci_jobs(text: str, label: str = "the workflow") -> list[str]:
    """Return the job names of a GitHub Actions workflow, in file order."""

    lines = text.split("\n")
    starts = [index for index, line in enumerate(lines) if line.rstrip() == JOBS_LINE]
    require(len(starts) == 1, f"{label} must hold the line {JOBS_LINE!r} once")
    jobs: list[str] = []
    for line in lines[starts[0] + 1 :]:
        if line[:1] not in ("", " ", "\t", "#"):
            break
        if not line.startswith("  ") or line.startswith("   "):
            continue
        body = line.strip()
        if not body or body.startswith("#"):
            continue
        match = _JOB.fullmatch(line)
        require(
            match is not None,
            f"{label}: a line at the job level is not a job key: {line!r}",
        )
        jobs.append(match.group(1))
    require(jobs, f"{label} has no jobs")
    require(len(set(jobs)) == len(jobs), f"{label} repeats a job")
    return jobs


def console_scripts(text: str, label: str = "pyproject.toml") -> list[str]:
    """Return the sorted names in ``[project.scripts]``."""

    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise RetroError(f"{label} is not valid TOML: {error}") from None
    project = data.get("project")
    require(isinstance(project, dict), f"{label} must hold a [project] table")
    scripts = project.get("scripts")
    require(
        isinstance(scripts, dict)
        and all(isinstance(value, str) for value in scripts.values()),
        f"{label} must map each name in [project.scripts] to a string",
    )
    return sorted(scripts)


def readiness_entries(payload: bytes, label: str) -> dict[str, int]:
    """Return the length of each list of the readiness file, by its key."""

    try:
        data = loads_strict(payload, label=label)
    except KernelLaunchError as error:
        raise RetroError(str(error)) from error
    require(
        isinstance(data, dict) and bool(data), f"{label} must be a non-empty object"
    )
    for key, value in data.items():
        require(isinstance(value, list), f"{label}: {key} must be a list")
    return {key: len(data[key]) for key in sorted(data)}


def head_mapping(
    config: RetroConfig, repository: PinnedRepository
) -> dict[str, object]:
    """Count the tree and the declared inputs of the pinned commit."""

    require(type(config) is RetroConfig, "config must be RetroConfig")
    require(
        repository.commit == config.commit,
        "the repository must pin the commit of the config",
    )
    entries = repository.entries()
    inputs = config.inputs
    return {
        "tracked_files": len(entries),
        "files": {
            rule.key: file_count(entries, rule) for rule in config.counting.file_counts
        },
        "ci_jobs": len(
            ci_jobs(repository.text(inputs.workflow.path), inputs.workflow.path)
        ),
        "console_scripts": len(
            console_scripts(
                repository.text(inputs.pyproject.path), inputs.pyproject.path
            )
        ),
        "readiness_entries": readiness_entries(
            repository.show(inputs.readiness.path), inputs.readiness.path
        ),
    }
