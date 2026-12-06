"""Strict loader of the declared inputs of the Day 89 radix prefix reuse lab.

``config/day-89-radix-serve.json`` declares four things:

- the served model: a seeded, untrained decoder, as the Day 87 load test
  declares it. ``serve_load_config.ModelSpec`` checks it;
- four seeded workloads. Three of them share prompt prefixes, and they are
  the Day 87 prefix cache workloads of ``prefix_cache_workload``: one shared
  system prompt, multi-turn chat that resends the history, and few-shot
  templates. The fourth is a control with no shared prefix at all;
- the radix tree: the most tokens of KV that it may keep;
- the timing sweep: the batch sizes, the devices, the CPU threads, the
  warmup and timed repeats and the run budget, as
  ``serve_load_config.LoadPlan`` checks them.

The loader refuses a missing or unknown field at every level and a bool as
an integer. Each output needs two tokens, so that each request has a time
per output token. One KV slot holds the longest prompt and its output, so
that request must fit the model context, and one such request must fit the
tree. The first warmup pass of each side also reads the memory of the
tree, so a config needs at least one warmup pass.

Nothing here imports torch, so the verifier can load a config on any host.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .memory_access_plan import canonical_json_bytes
from .prefix_cache_blocks import PrefixCacheError
from .prefix_cache_workload import (
    FewShot,
    MultiTurnChat,
    SharedSystemPrompt,
    TokenRange,
)
from .serve_load_config import (
    LoadPlan,
    ModelSpec,
    ServeLoadError,
)

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
MAX_SEED = 2**32 - 1
MAX_WORKLOAD_REQUESTS = 128
MAX_CAPACITY_TOKENS = 1 << 16
# TPOT divides the time after the first token by the tokens after it.
MIN_OUTPUT_TOKENS = 2
MODES = ("no-reuse", "reuse-fcfs", "reuse-lpm")
WORKLOAD_NAMES = ("shared-system-prompt", "multi-turn-chat", "few-shot", "control")
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "model",
    "workloads",
    "cache",
    "load",
}
_MODEL_FIELDS = {
    "seed",
    "vocab_size",
    "block_size",
    "embedding_dim",
    "head_count",
    "layer_count",
    "feed_forward_expansion",
}
_WORKLOAD_FIELDS = {"seed", *WORKLOAD_NAMES}
_SHARED_FIELDS = {"requests", "system_tokens", "user_tokens", "output_tokens"}
_CHAT_FIELDS = {
    "conversations",
    "turns",
    "first_user_tokens",
    "user_tokens",
    "output_tokens",
}
_SHOT_FIELDS = {
    "requests",
    "templates",
    "instruction_tokens",
    "examples",
    "example_tokens",
    "query_tokens",
    "output_tokens",
}
_CONTROL_FIELDS = {"requests", "prompt_tokens", "output_tokens"}
_CACHE_FIELDS = {"capacity_tokens"}
_LOAD_FIELDS = {
    "batch_sizes",
    "devices",
    "cpu_threads",
    "warmup",
    "repeats",
    "max_runtime_seconds",
}


class RadixServeError(ValueError):
    """Raised when a Day 89 input, run or report breaks its contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RadixServeError(message)


def _count(value: object, name: str, low: int, high: int) -> int:
    _require(
        type(value) is int and low <= value <= high,
        f"{name} must be an integer in [{low}, {high}]",
    )
    return value


def _object(value: object, expected: set[str], label: str) -> Mapping:
    try:
        return _fields(value, expected, label)
    except KernelLaunchError as error:
        raise RadixServeError(str(error)) from error


def _range(value: object, label: str) -> TokenRange:
    _require(
        type(value) is list and len(value) == 2,
        f"{label} must be a [low, high] JSON array",
    )
    try:
        return TokenRange(value[0], value[1])
    except PrefixCacheError as error:
        raise RadixServeError(f"{label}: {error}") from error


@dataclass(frozen=True)
class ControlPrompts:
    """Prompts that share no prefix: request ``i`` starts with token ``i``.

    The rest of each prompt is a seeded draw, as in the other workloads. No
    two first tokens are equal, so no request can match any token of the
    tree, and the reuse sides measure only what the tree costs.
    """

    requests: int
    prompt_tokens: TokenRange
    output_tokens: TokenRange
    name: ClassVar[str] = "control"

    def __post_init__(self) -> None:
        _count(self.requests, "control requests", 1, MAX_WORKLOAD_REQUESTS)
        _require(
            type(self.prompt_tokens) is TokenRange
            and type(self.output_tokens) is TokenRange,
            "control token counts must be TokenRange",
        )

    @property
    def max_request_tokens(self) -> int:
        return self.prompt_tokens.high + self.output_tokens.high

    def to_mapping(self) -> dict[str, object]:
        return {
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens.to_mapping(),
            "output_tokens": self.output_tokens.to_mapping(),
        }


Workload = SharedSystemPrompt | MultiTurnChat | FewShot | ControlPrompts
_TYPES = (SharedSystemPrompt, MultiTurnChat, FewShot, ControlPrompts)


def request_count(workload: Workload) -> int:
    """The requests of one workload; a chat sends one for each turn."""

    if isinstance(workload, MultiTurnChat):
        return workload.conversations * workload.turns
    return workload.requests


@dataclass(frozen=True)
class WorkloadSet:
    """The seed and the four workloads, in the fixed order of the lab."""

    seed: int
    workloads: tuple[Workload, ...]

    def __post_init__(self) -> None:
        _count(self.seed, "workload seed", 0, MAX_SEED)
        _require(
            type(self.workloads) is tuple
            and tuple(type(item) for item in self.workloads) == _TYPES,
            f"workloads must be {WORKLOAD_NAMES}, in that order",
        )
        for workload in self.workloads:
            _count(
                request_count(workload),
                f"{workload.name} requests",
                1,
                MAX_WORKLOAD_REQUESTS,
            )
            _require(
                workload.output_tokens.low >= MIN_OUTPUT_TOKENS,
                f"{workload.name}: each output needs {MIN_OUTPUT_TOKENS} tokens",
            )

    def to_mapping(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            **{item.name: item.to_mapping() for item in self.workloads},
        }


@dataclass(frozen=True)
class CacheSpec:
    """The most tokens of KV that the radix tree keeps after each insert."""

    capacity_tokens: int

    def __post_init__(self) -> None:
        _count(self.capacity_tokens, "capacity_tokens", 1, MAX_CAPACITY_TOKENS)

    def to_mapping(self) -> dict[str, int]:
        return {"capacity_tokens": self.capacity_tokens}


@dataclass(frozen=True)
class RadixServeConfig:
    """Every declared input of the lab and the sweep that it runs."""

    name: str
    statement: str
    model: ModelSpec
    workloads: WorkloadSet
    cache: CacheSpec
    load: LoadPlan

    def __post_init__(self) -> None:
        _require(
            type(self.name) is str and _SLUG.fullmatch(self.name) is not None,
            "config name must be a lowercase slug",
        )
        _require(
            type(self.statement) is str
            and 0 < len(self.statement) <= 800
            and self.statement == self.statement.strip()
            and self.statement.isascii()
            and self.statement.isprintable(),
            "statement must be printable ASCII text of at most 800 characters",
        )
        _require(
            type(self.model) is ModelSpec
            and type(self.workloads) is WorkloadSet
            and type(self.cache) is CacheSpec
            and type(self.load) is LoadPlan,
            "the config needs a model, workloads, a cache and a load plan",
        )
        _require(
            self.slot_tokens <= self.model.block_size,
            "the longest request and its output must fit block_size",
        )
        _require(
            self.cache.capacity_tokens >= self.slot_tokens,
            "the tree must hold the longest request and its output",
        )
        control = self.workloads.workloads[-1]
        _require(
            control.requests <= self.model.vocab_size,
            "each control prompt needs its own first token in the vocabulary",
        )
        smallest = min(request_count(item) for item in self.workloads.workloads)
        _require(
            self.load.batch_sizes[-1] <= smallest,
            "a batch size must not exceed the requests of any workload",
        )
        _require(
            self.load.warmup >= 1,
            "each side needs one warmup pass, which also reads the tree memory",
        )

    @property
    def slot_tokens(self) -> int:
        """Tokens one KV slot reserves: the longest request and its output."""

        return max(item.max_request_tokens for item in self.workloads.workloads)

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "model": self.model.to_mapping(),
            "workloads": self.workloads.to_mapping(),
            "cache": self.cache.to_mapping(),
            "load": self.load.to_mapping(),
        }

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON mapping, so file layout does not matter."""

        return sha256(canonical_json_bytes(self.to_mapping())).hexdigest()


def _workloads(value: object) -> WorkloadSet:
    data = _object(value, _WORKLOAD_FIELDS, "workloads")
    shared = _object(data["shared-system-prompt"], _SHARED_FIELDS, "shared")
    chat = _object(data["multi-turn-chat"], _CHAT_FIELDS, "multi-turn-chat")
    shot = _object(data["few-shot"], _SHOT_FIELDS, "few-shot")
    control = _object(data["control"], _CONTROL_FIELDS, "control")
    try:
        items = (
            SharedSystemPrompt(
                requests=shared["requests"],
                system_tokens=shared["system_tokens"],
                user_tokens=_range(shared["user_tokens"], "user_tokens"),
                output_tokens=_range(shared["output_tokens"], "output_tokens"),
            ),
            MultiTurnChat(
                conversations=chat["conversations"],
                turns=chat["turns"],
                first_user_tokens=_range(
                    chat["first_user_tokens"], "first_user_tokens"
                ),
                user_tokens=_range(chat["user_tokens"], "user_tokens"),
                output_tokens=_range(chat["output_tokens"], "output_tokens"),
            ),
            FewShot(
                requests=shot["requests"],
                templates=shot["templates"],
                instruction_tokens=shot["instruction_tokens"],
                examples=shot["examples"],
                example_tokens=_range(shot["example_tokens"], "example_tokens"),
                query_tokens=_range(shot["query_tokens"], "query_tokens"),
                output_tokens=_range(shot["output_tokens"], "output_tokens"),
            ),
            ControlPrompts(
                requests=control["requests"],
                prompt_tokens=_range(control["prompt_tokens"], "prompt_tokens"),
                output_tokens=_range(control["output_tokens"], "output_tokens"),
            ),
        )
    except PrefixCacheError as error:
        raise RadixServeError(f"workloads: {error}") from error
    return WorkloadSet(seed=data["seed"], workloads=items)


def parse_config(value: object) -> RadixServeConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _object(value, _CONFIG_FIELDS, "config")
    _require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    model = _object(config["model"], _MODEL_FIELDS, "model")
    cache = _object(config["cache"], _CACHE_FIELDS, "cache")
    load = _object(config["load"], _LOAD_FIELDS, "load")
    for field in ("batch_sizes", "devices"):
        _require(type(load[field]) is list, f"{field} must be a JSON array")
    try:
        return RadixServeConfig(
            name=config["name"],
            statement=config["statement"],
            model=ModelSpec(**model),
            workloads=_workloads(config["workloads"]),
            cache=CacheSpec(**cache),
            load=LoadPlan(
                **{
                    **load,
                    "batch_sizes": tuple(load["batch_sizes"]),
                    "devices": tuple(load["devices"]),
                }
            ),
        )
    except ServeLoadError as error:
        raise RadixServeError(str(error)) from error
    except TypeError as error:
        raise RadixServeError(f"invalid config: {error}") from error


def read_config(path: Path) -> tuple[bytes, RadixServeConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise RadixServeError(str(error)) from error
    return payload, parse_config(decoded)


def load_config(path: Path) -> RadixServeConfig:
    return read_config(path)[1]
