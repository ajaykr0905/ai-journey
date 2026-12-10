"""Strict loader of the Day 90 clean-environment audit plan.

``config/day-90-platform-release.json`` holds two things:

* the numpy requirement, and the index that the audit uses for numpy when
  no ``--find-links`` wheelhouse is given;
* the component steps, in their order. Each step names one installed
  console script, its arguments, the earlier steps that must pass first and
  the checks of its last stdout line.

An argument is a plain word such as ``verify`` or ``--config``, or a path
under one of two roots. ``{source}/`` names a file of the exported commit,
and ``{work}/`` names a file in the working directory of the audit. So no
step names a path of this host, and none can reach outside those roots.

A step passes when it exits 0 and each of its checks holds:

* ``seal``: the last line holds ``=`` and these 64 hex digits, as the
  summary line of each sealed lab report does;
* ``fields``: the last line is a JSON object, and each dotted key holds
  this value;
* ``same_seal_as``: the ``report_sha256`` of the JSON last line equals the
  one of an earlier step, so a verifier read the report that a run wrote.

The steps that set up the environment are not in the config. The audit
code fixes them, and their ids are reserved here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .kernel_launch_io import canonical_sha256
from .platform_release_io import (
    PlatformReleaseError,
    fields,
    read_json,
    repo_path,
    require,
    schema_version,
    slug,
    text,
)

SCHEMA_VERSION = 1
ROOTS = ("source", "work")
SETUP_STEPS = (
    "source-archive",
    "build-wheel",
    "create-venv",
    "install-wheel",
    "install-numpy",
    "probe-isolation",
    "pip-freeze",
)
MAX_STEPS = 48
MAX_ARGS = 24
MAX_FIELDS = 8
_CONFIG_FIELDS = {"schema_version", "name", "statement", "numpy", "steps"}
_NUMPY_FIELDS = {"requirement", "index_url"}
_STEP_FIELDS = {
    "id",
    "component",
    "command",
    "args",
    "after",
    "seal",
    "fields",
    "same_seal_as",
}
_COMMAND = re.compile(r"ai-journey-[a-z0-9]+(?:-[a-z0-9]+)*")
_WORD = re.compile(r"(?:--)?[a-z0-9]+(?:-[a-z0-9]+)*")
_ROOTED = re.compile(r"\{(source|work)\}/(.+)")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_KEY = re.compile(r"[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*){0,3}")
_REQUIREMENT = re.compile(r"numpy(?:(?:>=|<=|==|<|>|!=|~=)[0-9]+(?:\.[0-9]+){0,2},?)+")
_URL = re.compile(r"https://[A-Za-z0-9.-]+(?:/[A-Za-z0-9._~-]+)*/?")


@dataclass(frozen=True)
class NumpySource:
    """The numpy requirement and the index for a host with no wheelhouse."""

    requirement: str
    index_url: str

    def __post_init__(self) -> None:
        require(
            type(self.requirement) is str
            and _REQUIREMENT.fullmatch(self.requirement) is not None
            and not self.requirement.endswith(","),
            "numpy requirement must be numpy with version bounds, such as "
            "numpy>=1.24,<2",
        )
        require(
            type(self.index_url) is str and _URL.fullmatch(self.index_url) is not None,
            "numpy index_url must be an https URL",
        )

    def to_mapping(self) -> dict[str, str]:
        return {"requirement": self.requirement, "index_url": self.index_url}


def _argument(value: object, label: str) -> str:
    require(type(value) is str, f"{label} must be a string")
    rooted = _ROOTED.fullmatch(value)
    if rooted is not None:
        repo_path(rooted.group(2), label)
        return value
    require(
        _WORD.fullmatch(value) is not None,
        f"{label} must be a plain word or a path under {{source}}/ or {{work}}/",
    )
    return value


def _scalar(value: object, label: str) -> object:
    require(
        type(value) in (bool, int, str),
        f"{label} must be a JSON boolean, integer or string",
    )
    if type(value) is str:
        text(value, label, 200)
    return value


@dataclass(frozen=True)
class Step:
    """One run of one installed console script, with the checks of its output."""

    id: str
    component: str
    command: str
    args: tuple[str, ...]
    after: tuple[str, ...]
    seal: str | None
    fields: tuple[tuple[str, object], ...] | None
    same_seal_as: str | None

    def __post_init__(self) -> None:
        slug(self.id, "a step id")
        require(self.id not in SETUP_STEPS, f"step id {self.id} is reserved")
        slug(self.component, f"{self.id} component")
        require(
            type(self.command) is str and _COMMAND.fullmatch(self.command) is not None,
            f"{self.id} command must be an ai-journey console script",
        )
        require(
            type(self.args) is tuple and 0 < len(self.args) <= MAX_ARGS,
            f"{self.id} args must hold 1 to {MAX_ARGS} arguments",
        )
        for index, item in enumerate(self.args):
            _argument(item, f"{self.id} argument {index}")
        require(
            type(self.after) is tuple and len(set(self.after)) == len(self.after),
            f"{self.id} after must name distinct steps",
        )
        for item in self.after:
            slug(item, f"{self.id} after")
        require(
            self.seal is None
            or (type(self.seal) is str and _SHA256.fullmatch(self.seal) is not None),
            f"{self.id} seal must be 64 lowercase hex digits or null",
        )
        if self.fields is not None:
            require(
                type(self.fields) is tuple and 0 < len(self.fields) <= MAX_FIELDS,
                f"{self.id} fields must hold 1 to {MAX_FIELDS} keys or be null",
            )
            keys = [key for key, _ in self.fields]
            require(len(set(keys)) == len(keys), f"{self.id} fields must not repeat")
            for key, value in self.fields:
                require(
                    type(key) is str and _KEY.fullmatch(key) is not None,
                    f"{self.id} field {key!r} must be a dotted lowercase key",
                )
                _scalar(value, f"{self.id} field {key}")
        if self.same_seal_as is not None:
            slug(self.same_seal_as, f"{self.id} same_seal_as")
            require(
                self.same_seal_as in self.after,
                f"{self.id} same_seal_as must be one of the steps in after",
            )
        require(
            (self.seal, self.fields, self.same_seal_as) != (None, None, None),
            f"{self.id} must check its output with seal, fields or same_seal_as",
        )

    def argv(self, roots: Mapping[str, Path]) -> list[str]:
        """Return the arguments with each root replaced by its directory."""

        resolved = []
        for item in self.args:
            rooted = _ROOTED.fullmatch(item)
            if rooted is None:
                resolved.append(item)
            else:
                resolved.append(str(roots[rooted.group(1)] / rooted.group(2)))
        return resolved

    def to_mapping(self) -> dict[str, object]:
        return {
            "id": self.id,
            "component": self.component,
            "command": self.command,
            "args": list(self.args),
            "after": list(self.after),
            "seal": self.seal,
            "fields": None if self.fields is None else dict(self.fields),
            "same_seal_as": self.same_seal_as,
        }


@dataclass(frozen=True)
class AuditConfig:
    """The numpy source and the component steps of the audit."""

    name: str
    statement: str
    numpy: NumpySource
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        slug(self.name, "config name")
        text(self.statement, "statement", 800)
        require(type(self.numpy) is NumpySource, "numpy must be NumpySource")
        require(
            type(self.steps) is tuple
            and 0 < len(self.steps) <= MAX_STEPS
            and all(type(item) is Step for item in self.steps),
            f"steps must hold 1 to {MAX_STEPS} steps",
        )
        seen: list[str] = []
        for step in self.steps:
            require(step.id not in seen, f"step id {step.id} repeats")
            missing = [item for item in step.after if item not in seen]
            require(
                not missing, f"{step.id} runs after steps that come later: {missing}"
            )
            seen.append(step.id)

    def step(self, identifier: str) -> Step:
        for item in self.steps:
            if item.id == identifier:
                return item
        raise PlatformReleaseError(f"the config has no step {identifier!r}")

    @property
    def pinned_seals(self) -> dict[str, str]:
        """The pinned seal of each step that has one, by step id."""

        return {item.id: item.seal for item in self.steps if item.seal is not None}

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "numpy": self.numpy.to_mapping(),
            "steps": [item.to_mapping() for item in self.steps],
        }

    def fingerprint(self) -> str:
        return canonical_sha256(self.to_mapping())


def _list(value: object, label: str) -> tuple:
    require(type(value) is list, f"{label} must be a JSON array")
    return tuple(value)


def _step(value: object, index: int) -> Step:
    raw = fields(value, _STEP_FIELDS, f"step {index}")
    checks = raw["fields"]
    if checks is not None:
        require(isinstance(checks, Mapping), f"step {index} fields must be an object")
        checks = tuple(checks.items())
    return Step(
        id=raw["id"],
        component=raw["component"],
        command=raw["command"],
        args=_list(raw["args"], f"step {index} args"),
        after=_list(raw["after"], f"step {index} after"),
        seal=raw["seal"],
        fields=checks,
        same_seal_as=raw["same_seal_as"],
    )


def parse_config(value: object) -> AuditConfig:
    """Build the audit plan from decoded JSON, refusing every unknown field."""

    config = fields(value, _CONFIG_FIELDS, "config")
    schema_version(config["schema_version"])
    steps = _list(config["steps"], "steps")
    require(len(steps) <= MAX_STEPS, f"steps must hold 1 to {MAX_STEPS} steps")
    return AuditConfig(
        name=config["name"],
        statement=config["statement"],
        numpy=NumpySource(**fields(config["numpy"], _NUMPY_FIELDS, "numpy")),
        steps=tuple(_step(item, index) for index, item in enumerate(steps)),
    )


def read_config(path: Path) -> tuple[bytes, AuditConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    payload, decoded = read_json(path, "config")
    try:
        return payload, parse_config(decoded)
    except TypeError as error:
        raise PlatformReleaseError(f"invalid config: {error}") from error


def load_config(path: Path) -> AuditConfig:
    return read_config(path)[1]
