"""Strict loader of the Day 87 prefix cache and disaggregation config.

``config/day-87-prefix-cache.json`` has two sections. ``cache`` fixes the
seeded synthetic workloads, the block sizes, the cache sizes and the batch
limit of the prefix cache grid. The workloads are lab choices, not
measurements of any real traffic. ``disaggregation`` fixes the prompt and
output lengths, the decode batch and the GPU and link pairs of the
disaggregation model, and names three earlier configs by file and digest:
the Day 61 model plan, the Day 82 declared A100 and H100 inputs and the Day
83 declared NVLink and InfiniBand inputs. This config copies no declared
number: ``prefix_cache_disagg`` reads them from those files.

``load_config`` refuses a missing or unknown field at every level, a bool as
an integer, a range that is not [low, high], a URL that is not https, a
reference that is not a plain file name with a SHA-256, a source that the
table lacks and a source that nothing cites.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .prefix_cache_blocks import PrefixCacheError, require, require_int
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
REFERENCE_ROLES = ("model_plan", "devices", "links")
MATH_PATHS = ("bf16", "fp16")
MAX_LENGTH = 1 << 20
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_FILE = re.compile(r"[a-z0-9][a-z0-9.-]{0,94}\.json")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "sources",
    "cache",
    "disaggregation",
}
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
_DISAGG_FIELDS = {
    "model_sources",
    "references",
    "math_path",
    "decode_streams",
    "prompt_tokens",
    "output_tokens",
    "pairs",
}
_REFERENCE_FIELDS = {"file", "sha256"}
_PAIR_FIELDS = {"device", "system"}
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


def _slugs(value: object, name: str) -> tuple[str, ...]:
    require(
        type(value) is tuple
        and value
        and all(type(item) is str and _SLUG.fullmatch(item) for item in value)
        and len(set(value)) == len(value),
        f"{name} must name distinct sources",
    )
    return value


def _lengths(value: object, name: str) -> tuple[int, ...]:
    require(
        type(value) is tuple
        and 1 <= len(value) <= 4
        and all(type(item) is int and 1 <= item <= MAX_LENGTH for item in value)
        and list(value) == sorted(set(value)),
        f"{name} must hold 1 to 4 increasing token counts in [1, {MAX_LENGTH}]",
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
class Reference:
    """One earlier config that the model reads, beside this config, by digest.

    The digest is SHA-256 of the canonical JSON of the decoded file, so a
    change of any value fails the load while a change of layout does not.
    """

    role: str
    file: str
    sha256: str

    def __post_init__(self) -> None:
        require(self.role in REFERENCE_ROLES, f"role must be one of {REFERENCE_ROLES}")
        require(
            type(self.file) is str and _FILE.fullmatch(self.file) is not None,
            f"{self.role} file must be a plain .json file name",
        )
        require(
            type(self.sha256) is str and _SHA256.fullmatch(self.sha256) is not None,
            f"{self.role} sha256 must be 64 lowercase hex digits",
        )

    def to_mapping(self) -> dict[str, str]:
        return {"file": self.file, "sha256": self.sha256}


@dataclass(frozen=True)
class Pair:
    """One GPU of the Day 82 config and the Day 83 system that holds such GPUs."""

    device: str
    system: str

    def __post_init__(self) -> None:
        _slug(self.device, "a pair device")
        _slug(self.system, "a pair system")

    def to_mapping(self) -> dict[str, str]:
        return {"device": self.device, "system": self.system}


@dataclass(frozen=True)
class DisaggregationSpec:
    """The grid of the disaggregation model and the configs that feed it."""

    model_sources: tuple[str, ...]
    references: tuple[Reference, ...]
    math_path: str
    decode_streams: int
    prompt_tokens: tuple[int, ...]
    output_tokens: tuple[int, ...]
    pairs: tuple[Pair, ...]

    def __post_init__(self) -> None:
        _slugs(self.model_sources, "model_sources")
        require(
            type(self.references) is tuple
            and all(type(item) is Reference for item in self.references)
            and tuple(item.role for item in self.references) == REFERENCE_ROLES,
            f"references must name {REFERENCE_ROLES}, in that order",
        )
        require(
            self.math_path in MATH_PATHS,
            f"math_path must be one of {MATH_PATHS}: the model plan stores 2 bytes",
        )
        require_int(self.decode_streams, "decode_streams", 1, 1024)
        _lengths(self.prompt_tokens, "prompt_tokens")
        _lengths(self.output_tokens, "output_tokens")
        require(
            type(self.pairs) is tuple
            and 1 <= len(self.pairs) <= 4
            and all(type(item) is Pair for item in self.pairs)
            and len(set(self.pairs)) == len(self.pairs),
            "pairs must hold 1 to 4 distinct pairs",
        )

    def reference(self, role: str) -> Reference:
        require(role in REFERENCE_ROLES, f"role must be one of {REFERENCE_ROLES}")
        return self.references[REFERENCE_ROLES.index(role)]

    def to_mapping(self) -> dict[str, object]:
        return {
            "model_sources": list(self.model_sources),
            "references": {item.role: item.to_mapping() for item in self.references},
            "math_path": self.math_path,
            "decode_streams": self.decode_streams,
            "prompt_tokens": list(self.prompt_tokens),
            "output_tokens": list(self.output_tokens),
            "pairs": [item.to_mapping() for item in self.pairs],
        }


@dataclass(frozen=True)
class PrefixCacheConfig:
    """The named grids of the Day 87 lab and the pages that they follow."""

    name: str
    statement: str
    sources: tuple[Source, ...]
    design_sources: tuple[str, ...]
    grid: CacheGrid
    disaggregation: DisaggregationSpec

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
        _slugs(self.design_sources, "design_sources")
        require(type(self.grid) is CacheGrid, "grid must be CacheGrid")
        require(
            type(self.disaggregation) is DisaggregationSpec,
            "disaggregation must be DisaggregationSpec",
        )
        cited = set(self.design_sources) | set(self.disaggregation.model_sources)
        missing = sorted(cited - set(keys))
        require(not missing, f"the config cites sources it lacks: {missing}")
        unused = sorted(set(keys) - cited)
        require(not unused, f"the config lists sources that nothing cites: {unused}")

    def source(self, key: str) -> Source:
        for source in self.sources:
            if source.key == key:
                return source
        raise PrefixCacheError(f"the config has no source {key!r}")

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
            "disaggregation": self.disaggregation.to_mapping(),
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


def _array(value: object, name: str) -> list:
    require(type(value) is list, f"{name} must be a JSON array")
    return value


def _disaggregation(value: object) -> DisaggregationSpec:
    spec = _object(value, _DISAGG_FIELDS, "disaggregation")
    references = _object(spec["references"], set(REFERENCE_ROLES), "references")
    return DisaggregationSpec(
        model_sources=tuple(_array(spec["model_sources"], "model_sources")),
        references=tuple(
            Reference(
                role,
                **_object(references[role], _REFERENCE_FIELDS, f"reference {role}"),
            )
            for role in REFERENCE_ROLES
        ),
        math_path=spec["math_path"],
        decode_streams=spec["decode_streams"],
        prompt_tokens=tuple(_array(spec["prompt_tokens"], "prompt_tokens")),
        output_tokens=tuple(_array(spec["output_tokens"], "output_tokens")),
        pairs=tuple(
            Pair(**_object(item, _PAIR_FIELDS, "pair"))
            for item in _array(spec["pairs"], "pairs")
        ),
    )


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
        _array(cache[field], field)
    workloads = _object(cache["workloads"], set(WORKLOAD_NAMES), "workloads")
    return PrefixCacheConfig(
        name=config["name"],
        statement=config["statement"],
        # Sorted by key, so a config read back from canonical JSON, which sorts
        # keys, equals the config read from its file.
        sources=tuple(
            Source(key, **_object(item, _SOURCE_FIELDS, f"source {key}"))
            for key, item in sorted(sources.items())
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
        disaggregation=_disaggregation(config["disaggregation"]),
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
