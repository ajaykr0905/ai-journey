"""Check the ten definition-of-done conditions of Project 3 against a checkout.

``config/day-90-definition-of-done.json`` holds each condition of the
governance file with its exact words. Each condition has a short title, a
status (``met``, ``partly-met`` or ``not-met``), its evidence and a gap.
Every condition that is not met must state its gap. The loader refuses
words that differ from ``CONDITION_TEXTS`` by one character.

The evidence has three kinds of items:

* a repository-relative file that must exist as a regular file and that
  ``git ls-files`` must list, so a local file that git does not track does
  not count;
* a CI job that must be a job of ``.github/workflows/ci.yml``;
* a short quote that a named tracked file must hold. The words must appear
  in the same order. A line break or a run of spaces counts as one space.

A status is a claim of the config, and the evidence is what supports it. So
the check passes when every item holds, also for a condition that is not
met. Nothing here runs a lab, a GPU or a network.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import MAX_FILE_BYTES, read_bounded
from .platform_release_io import (
    PlatformReleaseError,
    PlatformReleaseUnavailableError,
    fields,
    flat,
    read_json,
    repo_path,
    require,
    schema_version,
    slug,
    text,
)

# The ten conditions and the release rule, word for word as the governance
# file of the curriculum states them.
CONDITION_TEXTS = (
    "Implement a small transformer in PyTorch and train it on a suitable open "
    "dataset.",
    "Provide deterministic runs, unit tests, gradient checks, and "
    "checkpoint/restart behavior.",
    "Compare at least three controlled configurations, such as precision, batch "
    "size, and sharding; change one intended independent variable at a time and "
    "record all fixed conditions.",
    "Run at least one real multi-GPU torchrun or FSDP experiment on NVIDIA GPUs. "
    "Local simulation may support development but must not be presented as "
    "distributed-GPU experience.",
    "Serve a small supported model using vLLM or SGLang.",
    "Measure throughput, GPU utilization, memory, p50/p95/p99 latency, monetary "
    "cost, and recovery time; record hardware, software versions, workload, and "
    "measurement window.",
    "Inject a worker or serving failure and document detection, failure mode, "
    "recovery steps, data or checkpoint loss, and recovery time.",
    "Instrument the system with OpenTelemetry, Prometheus, and Grafana.",
    "Publish a scale-limited LoRA-versus-full-fine-tuning reproduction with "
    "hypothesis, method, result, uncertainty, limitations, and negative findings.",
    "Release a reproducible repository, architecture diagram, short demo, and "
    "concise technical report built only from public, independently produced "
    "material.",
)
RELEASE_RULE = (
    "The artifact is not done if results cannot be reproduced from a clean "
    "environment, failed runs are hidden, hardware details are missing, or the "
    "report makes a larger claim than the experiment tests."
)
STATUSES = ("met", "partly-met", "not-met")
CI_WORKFLOW = ".github/workflows/ci.yml"
EVIDENCE_KINDS = ("paths", "ci_jobs", "quotes")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "release_rule",
    "conditions",
}
_CONDITION_FIELDS = {"id", "title", "text", "status", "evidence", "gap"}
_EVIDENCE_FIELDS = set(EVIDENCE_KINDS)
_QUOTE_FIELDS = {"file", "text"}
_TITLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ,/-]{0,46}[A-Za-z0-9]")
_JOB = re.compile(r"^  ([a-z0-9-]+):$", re.MULTILINE)
MAX_ITEMS = 64
GIT_TIMEOUT_SECONDS = 120

GitRunner = Callable[[Sequence[str]], subprocess.CompletedProcess]


@dataclass(frozen=True)
class Quote:
    """Words that a tracked file must hold, in the same order."""

    file: str
    text: str

    def __post_init__(self) -> None:
        repo_path(self.file, "a quote file")
        text(self.text, f"a quote of {self.file}", 400)

    def to_mapping(self) -> dict[str, str]:
        return {"file": self.file, "text": self.text}


@dataclass(frozen=True)
class Evidence:
    """The tracked files, CI jobs and quotes that support one status."""

    paths: tuple[str, ...]
    ci_jobs: tuple[str, ...]
    quotes: tuple[Quote, ...]

    def __post_init__(self) -> None:
        for name, items in zip(EVIDENCE_KINDS, (self.paths, self.ci_jobs, self.quotes)):
            require(
                type(items) is tuple and len(items) <= MAX_ITEMS,
                f"evidence {name} must be a list of at most {MAX_ITEMS} items",
            )
        for item in self.paths:
            repo_path(item, "an evidence path")
        for item in self.ci_jobs:
            slug(item, "a CI job")
        require(
            all(type(item) is Quote for item in self.quotes),
            "evidence quotes must be Quote",
        )
        for name, items in zip(EVIDENCE_KINDS, (self.paths, self.ci_jobs, self.quotes)):
            require(len(set(items)) == len(items), f"evidence {name} must not repeat")
        require(self.items > 0, "evidence must name at least one item")

    @property
    def items(self) -> int:
        return len(self.paths) + len(self.ci_jobs) + len(self.quotes)

    def to_mapping(self) -> dict[str, list]:
        return {
            "paths": list(self.paths),
            "ci_jobs": list(self.ci_jobs),
            "quotes": [item.to_mapping() for item in self.quotes],
        }


@dataclass(frozen=True)
class Condition:
    """One condition: its exact words, a status, the evidence and the gap."""

    id: int
    title: str
    text: str
    status: str
    evidence: Evidence
    gap: str | None

    def __post_init__(self) -> None:
        require(
            type(self.id) is int and 1 <= self.id <= len(CONDITION_TEXTS),
            f"a condition id must be an integer in [1, {len(CONDITION_TEXTS)}]",
        )
        require(
            type(self.title) is str and _TITLE.fullmatch(self.title) is not None,
            f"condition {self.id} title must be 2 to 48 letters, digits, spaces, "
            "commas, slashes or hyphens",
        )
        require(
            self.text == CONDITION_TEXTS[self.id - 1],
            f"condition {self.id} text must be the exact words of the governance file",
        )
        require(
            self.status in STATUSES, f"condition {self.id} status must be in {STATUSES}"
        )
        require(
            type(self.evidence) is Evidence,
            f"condition {self.id} evidence must be Evidence",
        )
        if self.gap is None:
            require(
                self.status == "met",
                f"condition {self.id} is {self.status}, so it must state its gap",
            )
        else:
            text(self.gap, f"condition {self.id} gap", 900)

    def to_mapping(self) -> dict[str, object]:
        return {
            "id": self.id,
            "title": self.title,
            "text": self.text,
            "status": self.status,
            "evidence": self.evidence.to_mapping(),
            "gap": self.gap,
        }


@dataclass(frozen=True)
class DefinitionOfDone:
    """The ten conditions in their order, with the release rule."""

    name: str
    statement: str
    release_rule: str
    conditions: tuple[Condition, ...]

    def __post_init__(self) -> None:
        slug(self.name, "config name")
        text(self.statement, "statement", 800)
        require(
            self.release_rule == RELEASE_RULE,
            "release_rule must be the exact words of the governance file",
        )
        require(
            type(self.conditions) is tuple
            and all(type(item) is Condition for item in self.conditions)
            and [item.id for item in self.conditions]
            == list(range(1, len(CONDITION_TEXTS) + 1)),
            f"conditions must be the {len(CONDITION_TEXTS)} conditions in id order",
        )

    def condition(self, identifier: int) -> Condition:
        for item in self.conditions:
            if item.id == identifier:
                return item
        raise PlatformReleaseError(f"the config has no condition {identifier}")

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "name": self.name,
            "statement": self.statement,
            "release_rule": self.release_rule,
            "conditions": [item.to_mapping() for item in self.conditions],
        }


def _list(value: object, label: str) -> tuple:
    require(type(value) is list, f"{label} must be a JSON array")
    return tuple(value)


def _evidence(value: object, label: str) -> Evidence:
    raw = fields(value, _EVIDENCE_FIELDS, label)
    quotes = _list(raw["quotes"], f"{label} quotes")
    return Evidence(
        paths=_list(raw["paths"], f"{label} paths"),
        ci_jobs=_list(raw["ci_jobs"], f"{label} ci_jobs"),
        quotes=tuple(
            Quote(**fields(item, _QUOTE_FIELDS, f"{label} quote")) for item in quotes
        ),
    )


def parse_definition(value: object) -> DefinitionOfDone:
    """Build the definition of done from decoded JSON, refusing unknown fields."""

    config = fields(value, _CONFIG_FIELDS, "config")
    schema_version(config["schema_version"])
    conditions = []
    for index, item in enumerate(_list(config["conditions"], "conditions"), start=1):
        raw = fields(item, _CONDITION_FIELDS, f"condition {index}")
        conditions.append(
            Condition(
                id=raw["id"],
                title=raw["title"],
                text=raw["text"],
                status=raw["status"],
                evidence=_evidence(raw["evidence"], f"condition {index} evidence"),
                gap=raw["gap"],
            )
        )
    return DefinitionOfDone(
        name=config["name"],
        statement=config["statement"],
        release_rule=config["release_rule"],
        conditions=tuple(conditions),
    )


def load_definition(path: Path) -> DefinitionOfDone:
    _, decoded = read_json(path, "definition of done")
    try:
        return parse_definition(decoded)
    except TypeError as error:
        raise PlatformReleaseError(f"invalid definition of done: {error}") from error


def ci_jobs(workflow: str) -> tuple[str, ...]:
    """Return the job names of a workflow, in their order, from its text."""

    require(type(workflow) is str, "workflow must be text")
    _, found, jobs = workflow.partition("\njobs:\n")
    require(found, f"{CI_WORKFLOW} has no top-level jobs key")
    return tuple(_JOB.findall(jobs))


def _git_environment() -> dict[str, str]:
    # A GIT_DIR or GIT_WORK_TREE of a caller, such as a hook, must not pick
    # another repository than the root.
    return {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }


def run_git(argv: Sequence[str]) -> subprocess.CompletedProcess:
    """Run one git command with no shell and no GIT_* variables of the caller."""

    try:
        return subprocess.run(
            list(argv),
            capture_output=True,
            check=False,
            timeout=GIT_TIMEOUT_SECONDS,
            env=_git_environment(),
        )
    except subprocess.TimeoutExpired as error:
        raise PlatformReleaseUnavailableError(
            f"git did not finish in {GIT_TIMEOUT_SECONDS} s"
        ) from error


def git_command(root: Path, *argv: str) -> list[str]:
    """Return the argv of a git command on ``root``; refuse a host without git."""

    git = shutil.which("git")
    if git is None:
        raise PlatformReleaseUnavailableError("git is not on PATH")
    return [git, "-C", str(root), *argv]


def require_work_tree(root: Path, *, runner: GitRunner = run_git) -> None:
    """Refuse a root that is not the top directory of a git work tree."""

    result = runner(git_command(root, "rev-parse", "--show-toplevel"))
    if result.returncode != 0:
        raise PlatformReleaseUnavailableError(f"{root} is not a git work tree")
    top = result.stdout.decode("utf-8", "surrogateescape").strip()
    if os.path.realpath(top) != os.path.realpath(root):
        raise PlatformReleaseUnavailableError(
            f"{root} is not the top directory of its git work tree"
        )


def tracked_files(root: Path, *, runner: GitRunner = run_git) -> frozenset[str]:
    """Return every path that ``git ls-files`` lists in the work tree at ``root``."""

    if not isinstance(root, Path):
        raise TypeError("root must be pathlib.Path")
    require_work_tree(root, runner=runner)
    result = runner(git_command(root, "ls-files", "-z"))
    if result.returncode != 0:
        raise PlatformReleaseUnavailableError(f"git ls-files failed in {root}")
    names = result.stdout.decode("utf-8", "surrogateescape").split("\0")
    return frozenset(name for name in names if name)


@dataclass(frozen=True)
class Missing:
    """One evidence item that does not hold, with the reason."""

    condition: int
    kind: str
    item: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    """The evidence count of one condition and the items that do not hold."""

    condition: Condition
    counts: Mapping[str, tuple[int, int]]
    missing: tuple[Missing, ...]

    @property
    def holds(self) -> bool:
        return not self.missing


class _Checkout:
    """Reads tracked regular files of the root, once each."""

    def __init__(self, root: Path, tracked: frozenset[str]) -> None:
        self.root = root
        self.tracked = tracked
        self._texts: dict[str, str | None] = {}

    def problem(self, name: str) -> str | None:
        if name not in self.tracked:
            return "git does not track it"
        path = self.root / name
        if path.is_symlink() or not path.is_file():
            return "it is not a regular file"
        return None

    def text(self, name: str) -> str | None:
        if name not in self._texts:
            try:
                payload = read_bounded(
                    self.root / name, limit=MAX_FILE_BYTES, label=name
                )
                self._texts[name] = payload.decode("utf-8")
            except (KernelLaunchError, UnicodeDecodeError):
                self._texts[name] = None
        return self._texts[name]


def _quote_problem(quote: Quote, checkout: _Checkout) -> str | None:
    reason = checkout.problem(quote.file)
    if reason is not None:
        return reason
    body = checkout.text(quote.file)
    if body is None:
        return "it is not UTF-8 text of at most 4 MiB"
    if flat(quote.text) not in flat(body):
        return "the file does not hold these words"
    return None


def _check(
    condition: Condition, checkout: _Checkout, jobs: tuple[str, ...] | None
) -> GateResult:
    evidence = condition.evidence
    problems: dict[str, list[tuple[str, str | None]]] = {
        "path": [(name, checkout.problem(name)) for name in evidence.paths],
        "ci_job": [
            (
                job,
                f"{CI_WORKFLOW} cannot be read"
                if jobs is None
                else (None if job in jobs else f"{CI_WORKFLOW} has no such job"),
            )
            for job in evidence.ci_jobs
        ],
        "quote": [
            (f"{quote.file}: {quote.text}", _quote_problem(quote, checkout))
            for quote in evidence.quotes
        ],
    }
    counts = {
        kind: (sum(reason is None for _, reason in items), len(items))
        for kind, items in problems.items()
    }
    missing = tuple(
        Missing(condition.id, kind, item, reason)
        for kind, items in problems.items()
        for item, reason in items
        if reason is not None
    )
    return GateResult(condition, counts, missing)


def check_gates(
    definition: DefinitionOfDone, root: Path, tracked: frozenset[str]
) -> tuple[GateResult, ...]:
    """Check every evidence item of every condition against the checkout."""

    if type(definition) is not DefinitionOfDone:
        raise TypeError("definition must be DefinitionOfDone")
    checkout = _Checkout(root, tracked)
    jobs = None
    if checkout.problem(CI_WORKFLOW) is None:
        workflow = checkout.text(CI_WORKFLOW)
        if workflow is not None:
            jobs = ci_jobs(workflow)
    return tuple(_check(item, checkout, jobs) for item in definition.conditions)


def gate_lines(results: Sequence[GateResult]) -> list[str]:
    """Return one line per condition, one per missing item, and the summary."""

    lines = []
    for result in results:
        condition = result.condition
        counts = " ".join(
            f"{kind}s={held}/{total}" for kind, (held, total) in result.counts.items()
        )
        lines.append(
            f"gate id={condition.id} status={condition.status} {counts} "
            f"holds={str(result.holds).lower()} title={condition.title!r}"
        )
        for item in result.missing:
            lines.append(
                f"missing id={item.condition} kind={item.kind} item={item.item!r} "
                f"reason={item.reason!r}"
            )
    statuses = [result.condition.status for result in results]
    held = sum(sum(h for h, _ in result.counts.values()) for result in results)
    total = sum(sum(t for _, t in result.counts.values()) for result in results)
    holds = all(result.holds for result in results)
    lines.append(
        f"gates conditions={len(results)} met={statuses.count('met')} "
        f"partly_met={statuses.count('partly-met')} "
        f"not_met={statuses.count('not-met')} evidence={held}/{total} "
        f"missing={total - held} holds={str(holds).lower()}"
    )
    return lines
