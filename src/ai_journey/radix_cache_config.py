"""Strict loader of the Day 89 radix cache config.

``config/day-89-radix-cache.json`` holds four things:

* the sources that the lab read, each with the date it was read;
* the Day 87 config, named by file and by the SHA-256 of its canonical
  JSON. The lab takes its workloads, block sizes, cache sizes and batch
  limit from that file, so both designs serve the same requests with the
  same budget. This config copies none of them;
* two declared lab costs: the microseconds of one computed prompt token
  and of one decoded output token, for the simulated time of a run;
* the statements of the paper that the lab follows, each with its section
  and its exact words.

``load_config`` refuses a missing or unknown field at every level, a cost
that is not a canonical positive decimal or not ``declared``, a URL that is
not https, a source that the table lacks, a source that nothing cites and a
repeated statement key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .prefix_cache_config import PrefixCacheConfig, Source, _object, _slug, _text
from .prefix_cache_config import parse_config as parse_day87_config
from .radix_cache_schedule import MAX_COST_MICROSECONDS, TokenCosts
from .radix_cache_tree import RadixCacheError, require

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
STATUS = "declared"
_FILE = re.compile(r"[a-z0-9][a-z0-9.-]{0,94}\.json")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DECIMAL = re.compile(r"(0|[1-9][0-9]{0,8})(\.[0-9]{0,8}[1-9])?")
_SECTION = re.compile(r"(A\.)?[1-9][0-9]?(\.[1-9][0-9]?)?(, footnote [1-9])?")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "sources",
    "design_sources",
    "workloads",
    "costs",
    "paper_statements",
}
_SOURCE_FIELDS = {"title", "url", "read_on"}
_REFERENCE_FIELDS = {"file", "sha256"}
COST_NAMES = ("prefill_microseconds_per_token", "decode_microseconds_per_token")
_COST_FIELDS = {"value", "status", "basis"}
_STATEMENT_FIELDS = {"key", "section", "source", "states"}


def _fields(value: object, expected: set[str], label: str) -> Mapping:
    try:
        return _object(value, expected, label)
    except ValueError as error:
        raise RadixCacheError(str(error)) from error


def _plain(value: object, name: str, limit: int) -> str:
    try:
        return _text(value, name, limit)
    except ValueError as error:
        raise RadixCacheError(str(error)) from error


def _key(value: object, name: str) -> str:
    try:
        return _slug(value, name)
    except ValueError as error:
        raise RadixCacheError(str(error)) from error


@dataclass(frozen=True)
class WorkloadReference:
    """The Day 87 config beside this config, by file name and digest.

    The digest is SHA-256 of the canonical JSON of the decoded file, so a
    change of any value fails the load while a change of layout does not.
    """

    file: str
    sha256: str

    def __post_init__(self) -> None:
        require(
            type(self.file) is str and _FILE.fullmatch(self.file) is not None,
            "workloads file must be a plain .json file name",
        )
        require(
            type(self.sha256) is str and _SHA256.fullmatch(self.sha256) is not None,
            "workloads sha256 must be 64 lowercase hex digits",
        )

    def to_mapping(self) -> dict[str, str]:
        return {"file": self.file, "sha256": self.sha256}


@dataclass(frozen=True)
class DeclaredCost:
    """One declared lab cost: a canonical decimal, its status and its basis."""

    value: str
    status: str
    basis: str

    def __post_init__(self) -> None:
        require(
            type(self.value) is str and _DECIMAL.fullmatch(self.value) is not None,
            "a cost value must be a canonical decimal string",
        )
        require(
            0 < Fraction(self.value) <= MAX_COST_MICROSECONDS,
            f"a cost must be in (0, {MAX_COST_MICROSECONDS}] microseconds",
        )
        require(self.status == STATUS, f"a cost status must be {STATUS!r}")
        _plain(self.basis, "a cost basis", 160)

    @property
    def fraction(self) -> Fraction:
        return Fraction(self.value)

    def to_mapping(self) -> dict[str, str]:
        return {"value": self.value, "status": self.status, "basis": self.basis}


@dataclass(frozen=True)
class PaperStatement:
    """The exact words of one statement of a cited paper, with its section."""

    key: str
    section: str
    source: str
    states: str

    def __post_init__(self) -> None:
        _key(self.key, "a statement key")
        require(
            type(self.section) is str and _SECTION.fullmatch(self.section) is not None,
            f"{self.key} section must name a section such as 3, 6.2 or A.3",
        )
        _key(self.source, f"{self.key} source")
        _plain(self.states, f"{self.key} words", 400)

    def to_mapping(self) -> dict[str, str]:
        return {
            "key": self.key,
            "section": self.section,
            "source": self.source,
            "states": self.states,
        }


@dataclass(frozen=True)
class RadixCacheConfig:
    """The Day 89 lab inputs: sources, the Day 87 reference, costs and statements."""

    name: str
    statement: str
    sources: tuple[Source, ...]
    design_sources: tuple[str, ...]
    workloads: WorkloadReference
    costs: tuple[DeclaredCost, DeclaredCost]
    paper_statements: tuple[PaperStatement, ...]

    def __post_init__(self) -> None:
        _key(self.name, "config name")
        _plain(self.statement, "statement", 600)
        require(
            type(self.sources) is tuple
            and self.sources
            and all(type(item) is Source for item in self.sources),
            "sources must be a nonempty tuple of Source",
        )
        keys = [item.key for item in self.sources]
        require(len(set(keys)) == len(keys), "sources must not repeat")
        require(
            type(self.design_sources) is tuple
            and self.design_sources
            and len(set(self.design_sources)) == len(self.design_sources),
            "design_sources must name distinct sources",
        )
        for key in self.design_sources:
            _key(key, "a design source")
        require(
            type(self.workloads) is WorkloadReference,
            "workloads must be WorkloadReference",
        )
        require(
            type(self.costs) is tuple
            and len(self.costs) == len(COST_NAMES)
            and all(type(item) is DeclaredCost for item in self.costs),
            f"costs must hold {COST_NAMES}",
        )
        require(
            type(self.paper_statements) is tuple
            and self.paper_statements
            and all(type(item) is PaperStatement for item in self.paper_statements),
            "paper_statements must be a nonempty tuple of PaperStatement",
        )
        names = [item.key for item in self.paper_statements]
        require(len(set(names)) == len(names), "statement keys must not repeat")
        cited = set(self.design_sources) | {
            item.source for item in self.paper_statements
        }
        missing = sorted(cited - set(keys))
        require(not missing, f"the config cites sources it lacks: {missing}")
        unused = sorted(set(keys) - cited)
        require(not unused, f"the config lists sources that nothing cites: {unused}")

    @property
    def token_costs(self) -> TokenCosts:
        return TokenCosts(self.costs[0].fraction, self.costs[1].fraction)

    def paper(self, key: str) -> PaperStatement:
        for item in self.paper_statements:
            if item.key == key:
                return item
        raise RadixCacheError(f"the config has no statement {key!r}")

    def source(self, key: str) -> Source:
        for item in self.sources:
            if item.key == key:
                return item
        raise RadixCacheError(f"the config has no source {key!r}")

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "sources": {item.key: item.to_mapping() for item in self.sources},
            "design_sources": list(self.design_sources),
            "workloads": self.workloads.to_mapping(),
            "costs": {
                name: item.to_mapping() for name, item in zip(COST_NAMES, self.costs)
            },
            "paper_statements": [item.to_mapping() for item in self.paper_statements],
        }


def parse_config(value: object) -> RadixCacheConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _fields(value, _CONFIG_FIELDS, "config")
    require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    sources = config["sources"]
    require(isinstance(sources, Mapping) and sources, "sources must be an object")
    require(type(config["design_sources"]) is list, "design_sources must be a list")
    costs = _fields(config["costs"], set(COST_NAMES), "costs")
    statements = config["paper_statements"]
    require(type(statements) is list, "paper_statements must be a JSON array")
    try:
        built_sources = tuple(
            Source(key, **_fields(item, _SOURCE_FIELDS, f"source {key}"))
            for key, item in sorted(sources.items())
        )
    except ValueError as error:
        raise RadixCacheError(str(error)) from error
    return RadixCacheConfig(
        name=config["name"],
        statement=config["statement"],
        sources=built_sources,
        design_sources=tuple(config["design_sources"]),
        workloads=WorkloadReference(
            **_fields(config["workloads"], _REFERENCE_FIELDS, "workloads")
        ),
        costs=tuple(
            DeclaredCost(**_fields(costs[name], _COST_FIELDS, f"cost {name}"))
            for name in COST_NAMES
        ),
        paper_statements=tuple(
            PaperStatement(**_fields(item, _STATEMENT_FIELDS, "paper statement"))
            for item in statements
        ),
    )


def _read_json(path: Path, label: str) -> tuple[bytes, object]:
    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label=label)
        return payload, loads_strict(payload, label=label)
    except KernelLaunchError as error:
        raise RadixCacheError(str(error)) from error


def read_config(path: Path) -> tuple[bytes, RadixCacheConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    payload, decoded = _read_json(path, "config")
    try:
        return payload, parse_config(decoded)
    except TypeError as error:
        raise RadixCacheError(f"invalid config: {error}") from error


def load_config(path: Path) -> RadixCacheConfig:
    return read_config(path)[1]


def parse_workloads(content: object, reference: WorkloadReference) -> PrefixCacheConfig:
    """Check decoded Day 87 JSON against its pin and parse it with the Day 87 loader."""

    require(type(reference) is WorkloadReference, "reference must be WorkloadReference")
    try:
        digest = canonical_sha256(content)
    except KernelLaunchError as error:
        raise RadixCacheError(str(error)) from error
    require(
        digest == reference.sha256,
        f"{reference.file} changed: its digest is not the one that the config pins",
    )
    try:
        return parse_day87_config(content)
    except TypeError as error:
        raise RadixCacheError(f"invalid {reference.file}: {error}") from error


def read_workloads(
    config: RadixCacheConfig, base: Path
) -> tuple[dict[str, object], PrefixCacheConfig]:
    """Read the pinned Day 87 config beside this config.

    Return the reference as a report embeds it, with the decoded file, and
    the Day 87 config that it parses to.
    """

    require(type(config) is RadixCacheConfig, "config must be RadixCacheConfig")
    reference = config.workloads
    _, decoded = _read_json(base / reference.file, reference.file)
    day87 = parse_workloads(decoded, reference)
    return {**reference.to_mapping(), "content": decoded}, day87
