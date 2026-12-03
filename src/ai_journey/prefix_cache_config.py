"""Strict loader of the Day 87 prefix cache config.

``config/day-87-prefix-cache.json`` fixes the seeded synthetic workloads, the
block sizes, the cache sizes and the batch limit of the prefix cache grid,
and names the public pages that the cache rules come from. The workloads
are lab choices, not measurements of any real traffic.

``load_config`` refuses a missing or unknown field at every level, a bool as
an integer, a range that is not [low, high], a URL that is not https, a
source that the table lacks and a source that nothing cites. The grid
itself checks that each cache size is whole blocks of every block size and
that every request fits the smallest cache on its own.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .prefix_cache_blocks import PrefixCacheError, require
from .prefix_cache_workload import (
    WORKLOAD_NAMES,
    CacheGrid,
    FewShot,
    MultiTurnChat,
    SharedSystemPrompt,
    TokenRange,
)

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CONFIG_FIELDS = {"schema_version", "name", "statement", "sources", "cache"}
_SOURCE_FIELDS = {"title", "url", "read_on"}
_CACHE_FIELDS = {
    "design_sources",
    "seed",
    "vocab_size",
    "block_sizes",
    "cache_tokens",
    "max_running",
    "workloads",
}
_WORKLOAD_FIELDS = {
    "shared-system-prompt": {
        "requests",
        "system_tokens",
        "user_tokens",
        "output_tokens",
    },
    "multi-turn-chat": {
        "conversations",
        "turns",
        "first_user_tokens",
        "user_tokens",
        "output_tokens",
    },
    "few-shot": {
        "requests",
        "templates",
        "instruction_tokens",
        "examples",
        "example_tokens",
        "query_tokens",
        "output_tokens",
    },
}
_RANGE_FIELDS = {
    "user_tokens",
    "output_tokens",
    "first_user_tokens",
    "example_tokens",
    "query_tokens",
}


def _object(value: object, expected: set[str], label: str) -> Mapping:
    try:
        return _fields(value, expected, label)
    except KernelLaunchError as error:
        raise PrefixCacheError(str(error)) from error


def _text(value: object, name: str, limit: int) -> str:
    require(
        type(value) is str
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.isascii()
        and value.isprintable(),
        f"{name} must be printable ASCII text of at most {limit} characters",
    )
    return value


def _slug(value: object, name: str) -> str:
    require(
        type(value) is str and _SLUG.fullmatch(value) is not None,
        f"{name} must be a lowercase slug",
    )
    return value


@dataclass(frozen=True)
class Source:
    """One public page that the lab's rules or inputs cite."""

    key: str
    title: str
    url: str
    read_on: str

    def __post_init__(self) -> None:
        _slug(self.key, "a source key")
        _text(self.title, f"{self.key} title", 160)
        _text(self.url, f"{self.key} url", 200)
        require(self.url.startswith("https://"), f"{self.key} url must be https")
        require(
            type(self.read_on) is str and _DATE.fullmatch(self.read_on) is not None,
            f"{self.key} read_on must be a YYYY-MM-DD date",
        )

    def to_mapping(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "read_on": self.read_on}


@dataclass(frozen=True)
class PrefixCacheConfig:
    """The named grid of the prefix cache lab and the pages that it follows."""

    name: str
    statement: str
    sources: tuple[Source, ...]
    design_sources: tuple[str, ...]
    grid: CacheGrid

    def __post_init__(self) -> None:
        _slug(self.name, "config name")
        _text(self.statement, "statement", 600)
        require(
            type(self.sources) is tuple
            and self.sources
            and all(type(source) is Source for source in self.sources),
            "sources must be a nonempty tuple of Source",
        )
        keys = [source.key for source in self.sources]
        require(len(set(keys)) == len(keys), "sources must not repeat")
        require(
            type(self.design_sources) is tuple
            and self.design_sources
            and len(set(self.design_sources)) == len(self.design_sources),
            "design_sources must name distinct sources",
        )
        missing = sorted(set(self.design_sources) - set(keys))
        require(not missing, f"the config cites sources it lacks: {missing}")
        unused = sorted(set(keys) - set(self.design_sources))
        require(not unused, f"the config lists sources that nothing cites: {unused}")
        require(type(self.grid) is CacheGrid, "grid must be CacheGrid")

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "sources": {source.key: source.to_mapping() for source in self.sources},
            "cache": {
                "design_sources": list(self.design_sources),
                **self.grid.to_mapping(),
            },
        }


def _range(value: object, label: str) -> TokenRange:
    require(
        type(value) is list and len(value) == 2,
        f"{label} must be a [low, high] array",
    )
    return TokenRange(value[0], value[1])


def _workload(name: str, value: object):
    item = dict(_object(value, _WORKLOAD_FIELDS[name], f"workload {name}"))
    for field in _RANGE_FIELDS & set(item):
        item[field] = _range(item[field], f"{name} {field}")
    kinds = {
        "shared-system-prompt": SharedSystemPrompt,
        "multi-turn-chat": MultiTurnChat,
        "few-shot": FewShot,
    }
    return kinds[name](**item)


def parse_config(value: object) -> PrefixCacheConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _object(value, _CONFIG_FIELDS, "config")
    require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    sources = config["sources"]
    require(isinstance(sources, Mapping) and sources, "sources must be an object")
    cache = _object(config["cache"], _CACHE_FIELDS, "cache")
    for field in ("design_sources", "block_sizes", "cache_tokens"):
        require(type(cache[field]) is list, f"{field} must be a JSON array")
    workloads = _object(cache["workloads"], set(WORKLOAD_NAMES), "workloads")
    return PrefixCacheConfig(
        name=config["name"],
        statement=config["statement"],
        sources=tuple(
            Source(key, **_object(item, _SOURCE_FIELDS, f"source {key}"))
            for key, item in sources.items()
        ),
        design_sources=tuple(cache["design_sources"]),
        grid=CacheGrid(
            seed=cache["seed"],
            vocab_size=cache["vocab_size"],
            block_sizes=tuple(cache["block_sizes"]),
            cache_tokens=tuple(cache["cache_tokens"]),
            max_running=cache["max_running"],
            workloads=tuple(
                _workload(name, workloads[name]) for name in WORKLOAD_NAMES
            ),
        ),
    )


def read_config(path: Path) -> tuple[bytes, PrefixCacheConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise PrefixCacheError(str(error)) from error
    try:
        return payload, parse_config(decoded)
    except TypeError as error:
        raise PrefixCacheError(f"invalid config: {error}") from error


def load_config(path: Path) -> PrefixCacheConfig:
    return read_config(path)[1]
