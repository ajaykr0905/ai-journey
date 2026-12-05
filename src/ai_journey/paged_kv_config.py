"""Strict loader of the declared inputs of the Day 86 paged KV lab.

Each declared input in ``config/day-86-paged-kv.json`` names its source and
its place in the source: a section, a table or a figure. It also gives the
words that the source prints and the status ``declared``. Some numbers are
choices of this lab, not values from a paper. They are the schema version,
the block sizes other than the default, the synthetic seed and the number
of synthetic requests. The references quote measurements of the paper's
authors. This host measured no number, and nothing on this host ran vLLM or
a GPU.

The paper prints KB and GB. The loader reads them as 2**10 and 2**30 bytes
and checks that reading three ways:

* 2 x 5120 x 40 x 2 = 819,200 bytes per token is 800 x 2**10, the 800 KB of
  section 3;
* 2048 tokens take 1,677,721,600 bytes, 1.5625 x 2**30, which rounds to the
  1.6 GB of section 3 (10**9 bytes would round to 1.7);
* 12 x 2**30 bytes hold 15,728 slots of 819,200 bytes, which round to the
  15.7K of Table 1 (12 x 10**9 bytes would hold 14,648).

The loader also checks that the parameters and the KV cache fit the GPU
(26 + 12 <= 40), that heads x head size = hidden size, and that the means of
Figure 11 give the 8.4x and 5.8x ratios of section 6.1. It refuses a
missing or unknown field at every level, a bool as an integer, a decimal
that is not plain digits, a URL that is not https, a cited source that the
table lacks and a listed source that no input cites.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .inference_kv import KVCacheLayout
from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .paged_kv_blocks import MAX_BLOCK_SIZE, PagedKVError, require_int

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
STATUS = "declared"
KIB = 1 << 10
GIB = 1 << 30
WORKLOAD_KEYS = ("sharegpt", "alpaca")
MAX_SYNTHETIC_REQUESTS = 4096
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "sources",
    "model",
    "server",
    "workloads",
    "ratios",
    "block_sizes",
    "default_block_size",
    "synthetic",
    "references",
}
_SOURCE_FIELDS = {"title", "url", "read_on"}
_DECLARED_FIELDS = {"value", "status", "source", "where", "states"}
_MODEL_INPUTS = (
    "layers",
    "hidden_size",
    "attention_heads",
    "bytes_per_element",
    "max_sequence_tokens",
    "kv_kb_per_token",
    "max_request_gb",
)
_SERVER_INPUTS = (
    "total_gpu_memory_gb",
    "parameter_size_gb",
    "kv_cache_gb",
    "kv_cache_slots_thousands",
)
_WORKLOAD_INPUTS = ("mean_prompt_tokens", "mean_output_tokens")
_RATIO_INPUTS = ("prompt_ratio", "output_ratio")
_REFERENCE_FIELDS = {"status", "source", "where", "states", "values"}
_BATCHED_SYSTEMS = {"orca_max", "vllm"}
_USAGE_FIELDS = {
    "orca_max": {
        "token_states",
        "reservation",
        "internal_fragmentation",
        "external_fragmentation_and_others",
    },
    "vllm": {"token_states"},
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PagedKVError(message)


def _text(value: object, name: str, limit: int = 400) -> str:
    _require(
        type(value) is str
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.isascii()
        and value.isprintable(),
        f"{name} must be printable ASCII text of at most {limit} characters",
    )
    return value


def _slug(value: object, name: str) -> str:
    _require(
        type(value) is str and _SLUG.fullmatch(value) is not None,
        f"{name} must be a lowercase slug",
    )
    return value


def _object(value: object, expected: set[str], label: str) -> Mapping[str, object]:
    try:
        return _fields(value, expected, label)
    except KernelLaunchError as error:
        raise PagedKVError(str(error)) from error


def printed_decimal(value: object, name: str) -> Fraction:
    """Return the exact value of a positive decimal as a source prints it."""

    _require(
        type(value) is str and _DECIMAL.fullmatch(value) is not None,
        f"{name} must be a decimal string of plain digits such as '161.31'",
    )
    number = Fraction(value)
    _require(number > 0, f"{name} must be positive")
    return number


def rounds_to(value: Fraction, printed: str) -> bool:
    """Return whether ``value`` rounds, half to even, to the printed decimal."""

    places = len(printed.partition(".")[2])
    return round(value, places) == Fraction(printed)


@dataclass(frozen=True)
class Source:
    """One public document that declared inputs cite."""

    key: str
    title: str
    url: str
    read_on: str

    def __post_init__(self) -> None:
        _slug(self.key, "a source key")
        _text(self.title, f"{self.key} title", 200)
        _text(self.url, f"{self.key} url", 200)
        _require(self.url.startswith("https://"), f"{self.key} url must be https")
        _require(
            type(self.read_on) is str and _DATE.fullmatch(self.read_on) is not None,
            f"{self.key} read_on must be a YYYY-MM-DD date",
        )

    def to_mapping(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "read_on": self.read_on}


@dataclass(frozen=True)
class Declared:
    """One declared input: its value, status, source, place and printed words."""

    value: object
    status: str
    source: str
    where: str
    states: str

    def __post_init__(self) -> None:
        _require(self.status == STATUS, f"status must be {STATUS!r}")
        _slug(self.source, "a cited source")
        _text(self.where, "where", 40)
        _text(self.states, "states")
        _require(
            type(self.value) is int or type(self.value) is str,
            "a declared value is an integer or a decimal string",
        )

    def integer(self, name: str, low: int, high: int) -> int:
        _require(type(self.value) is int, f"{name} must be a JSON integer")
        return require_int(self.value, name, low, high)

    def decimal(self, name: str) -> Fraction:
        return printed_decimal(self.value, name)

    def to_mapping(self) -> dict[str, object]:
        return {
            "value": self.value,
            "status": self.status,
            "source": self.source,
            "where": self.where,
            "states": self.states,
        }


def _declared(value: object, label: str) -> Declared:
    item = _object(value, _DECLARED_FIELDS, label)
    return Declared(
        item["value"], item["status"], item["source"], item["where"], item["states"]
    )


@dataclass(frozen=True)
class ModelShape:
    """The declared shape of OPT-13B and the KV bytes that follow from it."""

    name: str
    inputs: Mapping[str, Declared]

    def __post_init__(self) -> None:
        _text(self.name, "model name", 40)
        _require(
            set(self.inputs) == set(_MODEL_INPUTS)
            and all(type(item) is Declared for item in self.inputs.values()),
            "the model must declare each input once",
        )
        _require(
            self.hidden_size % self.attention_heads == 0,
            "attention_heads must divide hidden_size",
        )
        kv = self.kv_bytes_per_token
        _require(
            kv == self.count("kv_kb_per_token", 1 << 20) * KIB,
            f"2 x layers x hidden x bytes = {kv} must equal the declared KB x 1024",
        )
        printed = self.inputs["max_request_gb"]
        printed.decimal("max_request_gb")
        _require(
            rounds_to(Fraction(self.max_request_bytes, GIB), printed.value),
            f"{self.max_request_bytes} bytes for one request must round to the "
            f"declared {printed.value} GB of 2**30 bytes",
        )

    def count(self, name: str, high: int) -> int:
        return self.inputs[name].integer(name, 1, high)

    @property
    def layers(self) -> int:
        return self.count("layers", 1024)

    @property
    def hidden_size(self) -> int:
        return self.count("hidden_size", 1 << 16)

    @property
    def attention_heads(self) -> int:
        return self.count("attention_heads", 1024)

    @property
    def bytes_per_element(self) -> int:
        return self.count("bytes_per_element", 8)

    @property
    def max_sequence_tokens(self) -> int:
        return self.count("max_sequence_tokens", 1 << 20)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.attention_heads

    def layout(self) -> KVCacheLayout:
        """Return the existing Day 61 cache layout for one request at full length."""

        return KVCacheLayout(
            layers=self.layers,
            kv_heads=self.attention_heads,
            head_dim=self.head_dim,
            context_tokens=self.max_sequence_tokens,
            batch_size=1,
            bytes_per_element=self.bytes_per_element,
        )

    @property
    def kv_bytes_per_token(self) -> int:
        return self.layout().bytes_per_token_per_sequence

    @property
    def max_request_bytes(self) -> int:
        return self.layout().total_bytes

    def to_mapping(self) -> dict[str, object]:
        return {
            "name": self.name,
            **{name: self.inputs[name].to_mapping() for name in _MODEL_INPUTS},
        }


@dataclass(frozen=True)
class ServerBudget:
    """The declared GPU memory split of Table 1 for the 13B model."""

    gpu: str
    inputs: Mapping[str, Declared]

    def __post_init__(self) -> None:
        _text(self.gpu, "gpu", 40)
        _require(
            set(self.inputs) == set(_SERVER_INPUTS)
            and all(type(item) is Declared for item in self.inputs.values()),
            "the server must declare each input once",
        )
        total = self.gigabytes("total_gpu_memory_gb")
        _require(
            self.gigabytes("parameter_size_gb") + self.gigabytes("kv_cache_gb")
            <= total,
            "the parameters and the KV cache must fit the GPU memory",
        )
        self.inputs["kv_cache_slots_thousands"].decimal("kv_cache_slots_thousands")

    def gigabytes(self, name: str) -> int:
        return self.inputs[name].integer(name, 1, 1 << 16)

    @property
    def kv_budget_bytes(self) -> int:
        return self.gigabytes("kv_cache_gb") * GIB

    def to_mapping(self) -> dict[str, object]:
        return {
            "gpu": self.gpu,
            **{name: self.inputs[name].to_mapping() for name in _SERVER_INPUTS},
        }


@dataclass(frozen=True)
class Workload:
    """The declared mean prompt and output lengths of one dataset (Figure 11)."""

    key: str
    name: str
    inputs: Mapping[str, Declared]

    def __post_init__(self) -> None:
        _slug(self.key, "a workload key")
        _text(self.name, f"{self.key} name", 40)
        _require(
            set(self.inputs) == set(_WORKLOAD_INPUTS)
            and all(type(item) is Declared for item in self.inputs.values()),
            f"{self.key} must declare each mean once",
        )
        for name in _WORKLOAD_INPUTS:
            self.mean(name)

    def mean(self, name: str) -> Fraction:
        return self.inputs[name].decimal(f"{self.key} {name}")

    @property
    def prompt_tokens(self) -> int:
        """Return the declared mean prompt length rounded half to even."""

        return round(self.mean("mean_prompt_tokens"))

    @property
    def output_tokens(self) -> int:
        return round(self.mean("mean_output_tokens"))

    def to_mapping(self) -> dict[str, object]:
        return {
            "key": self.key,
            "name": self.name,
            **{name: self.inputs[name].to_mapping() for name in _WORKLOAD_INPUTS},
        }


@dataclass(frozen=True)
class Reference:
    """Values that the paper measured and that this lab only quotes."""

    key: str
    status: str
    source: str
    where: str
    states: str
    values: Mapping[str, Mapping[str, str]]

    def __post_init__(self) -> None:
        Declared(1, self.status, self.source, self.where, self.states)
        for row, cells in self.values.items():
            for column, text in cells.items():
                printed_decimal(text, f"{self.key} {row} {column}")

    def to_mapping(self) -> dict[str, object]:
        return {
            "status": self.status,
            "source": self.source,
            "where": self.where,
            "states": self.states,
            "values": {row: dict(cells) for row, cells in self.values.items()},
        }


@dataclass(frozen=True)
class PagedKVConfig:
    """Every declared input of the lab, and the block sizes and seeds it uses."""

    name: str
    statement: str
    sources: tuple[Source, ...]
    model: ModelShape
    server: ServerBudget
    workloads: tuple[Workload, ...]
    ratios: Mapping[str, Declared]
    block_sizes: tuple[int, ...]
    default_block_size: Declared
    synthetic_seed: int
    synthetic_requests: int
    references: tuple[Reference, ...]

    def __post_init__(self) -> None:
        _slug(self.name, "config name")
        _text(self.statement, "statement")
        keys = [source.key for source in self.sources]
        _require(bool(keys) and len(set(keys)) == len(keys), "sources must not repeat")
        # Canonical JSON sorts the source table, so the dataclass keeps that order
        # and a config equals its own canonical JSON round trip.
        _require(keys == sorted(keys), "sources must be sorted by key")
        _require(
            tuple(item.key for item in self.workloads) == WORKLOAD_KEYS,
            f"workloads must be {WORKLOAD_KEYS} in that order",
        )
        _require(
            type(self.block_sizes) is tuple
            and 1 <= len(self.block_sizes) <= 8
            and all(
                type(size) is int and 1 <= size <= MAX_BLOCK_SIZE
                for size in self.block_sizes
            )
            and list(self.block_sizes) == sorted(set(self.block_sizes)),
            f"block_sizes must be up to 8 increasing sizes in [1, {MAX_BLOCK_SIZE}]",
        )
        default = self.default_block_size.integer("default_block_size", 1, 256)
        _require(default in self.block_sizes, "block_sizes must hold the default")
        require_int(self.synthetic_seed, "synthetic seed", 0, (1 << 32) - 1)
        require_int(
            self.synthetic_requests, "synthetic requests", 1, MAX_SYNTHETIC_REQUESTS
        )
        _require(set(self.ratios) == set(_RATIO_INPUTS), "ratios must hold both")
        sharegpt, alpaca = self.workloads
        for name, field in zip(_RATIO_INPUTS, _WORKLOAD_INPUTS):
            printed = self.ratios[name]
            printed.decimal(name)
            ratio = sharegpt.mean(field) / alpaca.mean(field)
            _require(
                rounds_to(ratio, printed.value),
                f"{field} of ShareGPT over Alpaca must round to {printed.value}",
            )
        slots = self.kv_slots
        printed = self.server.inputs["kv_cache_slots_thousands"].value
        _require(
            rounds_to(Fraction(slots, 1000), printed),
            f"{slots} slots in the KV budget must round to the declared {printed}K",
        )
        self._check_references()
        cited = [item.source for item in self._declared()]
        cited += [reference.source for reference in self.references]
        missing = sorted(set(cited) - set(keys))
        _require(not missing, f"inputs cite sources that the table lacks: {missing}")
        unused = sorted(set(keys) - set(cited))
        _require(not unused, f"the table lists sources that no input cites: {unused}")

    def _declared(self) -> list[Declared]:
        items = [*self.model.inputs.values(), *self.server.inputs.values()]
        for workload in self.workloads:
            items += workload.inputs.values()
        return [*items, *self.ratios.values(), self.default_block_size]

    def _check_references(self) -> None:
        _require(
            [reference.key for reference in self.references]
            == ["batched_requests", "kv_cache_usage_percent"],
            "references must be batched_requests then kv_cache_usage_percent",
        )
        batched, usage = self.references
        _require(
            set(batched.values) == set(WORKLOAD_KEYS)
            and all(
                set(cells) == _BATCHED_SYSTEMS for cells in batched.values.values()
            ),
            "batched_requests must give orca_max and vllm for each workload",
        )
        _require(
            {row: set(cells) for row, cells in usage.values.items()} == _USAGE_FIELDS,
            "kv_cache_usage_percent must give the Figure 2 fields of each system",
        )

    @property
    def kv_bytes_per_token(self) -> int:
        return self.model.kv_bytes_per_token

    @property
    def kv_budget_bytes(self) -> int:
        return self.server.kv_budget_bytes

    @property
    def kv_slots(self) -> int:
        """Return the whole token slots that the KV budget holds."""

        return self.kv_budget_bytes // self.kv_bytes_per_token

    def workload(self, key: str) -> Workload:
        for item in self.workloads:
            if item.key == key:
                return item
        raise PagedKVError(f"the config declares no workload {key!r}")

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "sources": {source.key: source.to_mapping() for source in self.sources},
            "model": self.model.to_mapping(),
            "server": self.server.to_mapping(),
            "workloads": [item.to_mapping() for item in self.workloads],
            "ratios": {name: self.ratios[name].to_mapping() for name in _RATIO_INPUTS},
            "block_sizes": list(self.block_sizes),
            "default_block_size": self.default_block_size.to_mapping(),
            "synthetic": {
                "seed": self.synthetic_seed,
                "requests": self.synthetic_requests,
            },
            "references": {
                reference.key: reference.to_mapping() for reference in self.references
            },
        }


def _reference(key: str, value: object) -> Reference:
    item = _object(value, _REFERENCE_FIELDS, f"reference {key}")
    rows = item["values"]
    _require(isinstance(rows, Mapping), f"reference {key} values must be an object")
    values = {}
    for row, cells in rows.items():
        _require(
            isinstance(cells, Mapping) and bool(cells),
            f"reference {key} {row} must be an object",
        )
        values[row] = dict(cells)
    return Reference(
        key, item["status"], item["source"], item["where"], item["states"], values
    )


def parse_config(value: object) -> PagedKVConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _object(value, _CONFIG_FIELDS, "config")
    _require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    sources = config["sources"]
    _require(
        isinstance(sources, Mapping) and bool(sources), "sources must be an object"
    )
    model = _object(config["model"], {"name", *_MODEL_INPUTS}, "model")
    server = _object(config["server"], {"gpu", *_SERVER_INPUTS}, "server")
    _require(type(config["workloads"]) is list, "workloads must be a JSON array")
    workloads = []
    for item in config["workloads"]:
        workload = _object(item, {"key", "name", *_WORKLOAD_INPUTS}, "workload")
        workloads.append(
            Workload(
                workload["key"],
                workload["name"],
                {
                    name: _declared(workload[name], f"{workload['key']} {name}")
                    for name in _WORKLOAD_INPUTS
                },
            )
        )
    ratios = _object(config["ratios"], set(_RATIO_INPUTS), "ratios")
    _require(type(config["block_sizes"]) is list, "block_sizes must be a JSON array")
    synthetic = _object(config["synthetic"], {"seed", "requests"}, "synthetic")
    references = config["references"]
    _require(isinstance(references, Mapping), "references must be an object")
    return PagedKVConfig(
        name=config["name"],
        statement=config["statement"],
        sources=tuple(
            Source(key, **_object(sources[key], _SOURCE_FIELDS, f"source {key}"))
            for key in sorted(sources)
        ),
        model=ModelShape(
            model["name"],
            {name: _declared(model[name], f"model {name}") for name in _MODEL_INPUTS},
        ),
        server=ServerBudget(
            server["gpu"],
            {
                name: _declared(server[name], f"server {name}")
                for name in _SERVER_INPUTS
            },
        ),
        workloads=tuple(workloads),
        ratios={name: _declared(ratios[name], name) for name in _RATIO_INPUTS},
        block_sizes=tuple(config["block_sizes"]),
        default_block_size=_declared(config["default_block_size"], "default"),
        synthetic_seed=synthetic["seed"],
        synthetic_requests=synthetic["requests"],
        references=tuple(_reference(key, item) for key, item in references.items()),
    )


def read_config(path: Path) -> tuple[bytes, PagedKVConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise PagedKVError(str(error)) from error
    try:
        return payload, parse_config(decoded)
    except TypeError as error:
        raise PagedKVError(f"invalid config: {error}") from error


def load_config(path: Path) -> PagedKVConfig:
    return read_config(path)[1]
