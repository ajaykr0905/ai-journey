"""Strict loader of the declared inputs of the Day 87 serving load test.

``config/day-87-serve-load.json`` declares four things:

- the served model: a seeded, untrained decoder of ``transformer_lab``;
- the seeded request mix: a count and the bounds of the prompt and output
  lengths in tokens;
- the load sweep: the batch sizes, the devices, the CPU threads, the warmup
  and timed repeats and the run budget;
- the hourly prices. Each price fact has its value, the status
  ``declared``, a public source page and the words that the page states,
  as in the Day 82 and Day 83 configs. The ``Source`` and ``Declared``
  records of ``collective_config`` hold them.

The loader refuses a missing or unknown field at every level, a bool as an
integer, a URL that is not https, a decimal that is not canonical, a source
that the table lacks and a source that no fact cites. A slot of the KV
cache holds one prompt and its whole output, so the longest prompt plus
the longest output must fit the model context.

Nothing here imports torch, so the verifier can load a config on any host.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .collective_config import Declared, Source
from .collective_schedule import CollectiveError
from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .memory_access_plan import canonical_json_bytes

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
STATUS = "declared"
DEVICES = ("cpu", "mps")
DTYPE = "float32"
ELEMENT_BYTES = 4
CURRENCY = "USD"
PRICE_FIELD = "retailPrice"
MAX_SEED = 2**32 - 1
MAX_VOCAB = 4096
MAX_BLOCK = 512
MAX_WIDTH = 1024
MAX_HEADS = 64
MAX_LAYERS = 12
MAX_EXPANSION = 8
MAX_REQUESTS = 256
MAX_BATCH_SIZES = 4
MAX_BATCH = 64
MAX_THREADS = 16
MAX_WARMUP = 10
MIN_REPEATS = 3
MAX_REPEATS = 50
MAX_RUNTIME_SECONDS = 900
MAX_PRICES = 4
MAX_GPUS = 64
MAX_VCPUS = 1024
# TPOT divides the time after the first token by the tokens after it, so
# each request needs a second output token.
MIN_OUTPUT_TOKENS = 2
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "model",
    "requests",
    "load",
    "sources",
    "price_basis",
    "prices",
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
_REQUEST_FIELDS = {
    "seed",
    "count",
    "min_prompt_tokens",
    "max_prompt_tokens",
    "min_output_tokens",
    "max_output_tokens",
}
_LOAD_FIELDS = {
    "batch_sizes",
    "devices",
    "cpu_threads",
    "warmup",
    "repeats",
    "max_runtime_seconds",
}
_SOURCE_FIELDS = {"title", "url", "read_on"}
_DECLARED_FIELDS = {"value", "status", "source", "states"}
_BASIS_FIELDS = {"currency", "price_field"}
_PRICE_FIELDS = {"key", "instance", "region", "usd_per_hour", "vcpus", "gpus"}


class ServeLoadError(ValueError):
    """Raised when a Day 87 input, run or report breaks its contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ServeLoadError(message)


def _count(value: object, name: str, low: int, high: int) -> int:
    _require(
        type(value) is int and low <= value <= high,
        f"{name} must be an integer in [{low}, {high}]",
    )
    return value


def _text(value: object, name: str, limit: int) -> str:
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


def _object(value: object, expected: set[str], label: str) -> Mapping:
    try:
        return _fields(value, expected, label)
    except KernelLaunchError as error:
        raise ServeLoadError(str(error)) from error


def _declared(value: object, label: str) -> Declared:
    item = _object(value, _DECLARED_FIELDS, label)
    try:
        return Declared(item["value"], item["status"], item["source"], item["states"])
    except CollectiveError as error:
        raise ServeLoadError(f"{label}: {error}") from error


def _source(key: object, value: object) -> Source:
    item = _object(value, _SOURCE_FIELDS, f"source {key}")
    try:
        return Source(key, item["title"], item["url"], item["read_on"])
    except CollectiveError as error:
        raise ServeLoadError(f"source {key}: {error}") from error


@dataclass(frozen=True)
class ModelSpec:
    """The seeded, untrained decoder that the engine serves.

    Every other ``TransformerConfig`` field keeps its default: no dropout,
    layer norm before attention and MLP, GELU and manual attention. The
    weights are a seeded draw, so the tokens are not text. The test times
    the shapes of the work, not the quality of an answer.
    """

    seed: int
    vocab_size: int
    block_size: int
    embedding_dim: int
    head_count: int
    layer_count: int
    feed_forward_expansion: int

    def __post_init__(self) -> None:
        _count(self.seed, "model seed", 0, MAX_SEED)
        _count(self.vocab_size, "vocab_size", 2, MAX_VOCAB)
        _count(self.block_size, "block_size", 2, MAX_BLOCK)
        _count(self.embedding_dim, "embedding_dim", 1, MAX_WIDTH)
        _count(self.head_count, "head_count", 1, MAX_HEADS)
        _count(self.layer_count, "layer_count", 1, MAX_LAYERS)
        _count(self.feed_forward_expansion, "feed_forward_expansion", 1, MAX_EXPANSION)
        _require(
            self.embedding_dim % self.head_count == 0,
            "embedding_dim must be a multiple of head_count",
        )

    @property
    def head_dim(self) -> int:
        return self.embedding_dim // self.head_count

    def to_mapping(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in sorted(_MODEL_FIELDS)}


@dataclass(frozen=True)
class RequestSpec:
    """The seeded mix: request count and the bounds of each length draw."""

    seed: int
    count: int
    min_prompt_tokens: int
    max_prompt_tokens: int
    min_output_tokens: int
    max_output_tokens: int

    def __post_init__(self) -> None:
        _count(self.seed, "request seed", 0, MAX_SEED)
        _count(self.count, "request count", 1, MAX_REQUESTS)
        _count(self.min_prompt_tokens, "min_prompt_tokens", 1, MAX_BLOCK)
        _count(
            self.max_prompt_tokens,
            "max_prompt_tokens",
            self.min_prompt_tokens,
            MAX_BLOCK,
        )
        _count(
            self.min_output_tokens, "min_output_tokens", MIN_OUTPUT_TOKENS, MAX_BLOCK
        )
        _count(
            self.max_output_tokens,
            "max_output_tokens",
            self.min_output_tokens,
            MAX_BLOCK,
        )

    def to_mapping(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in sorted(_REQUEST_FIELDS)}


@dataclass(frozen=True)
class LoadPlan:
    """The batch sizes, the devices and the repeats of one run.

    The CPU always runs. ``mps`` runs only when torch reports it, and a
    report names a device that did not run.
    """

    batch_sizes: tuple[int, ...]
    devices: tuple[str, ...]
    cpu_threads: int
    warmup: int
    repeats: int
    max_runtime_seconds: int

    def __post_init__(self) -> None:
        sizes = self.batch_sizes
        _require(
            type(sizes) is tuple
            and 1 <= len(sizes) <= MAX_BATCH_SIZES
            and all(type(size) is int and 1 <= size <= MAX_BATCH for size in sizes)
            and list(sizes) == sorted(set(sizes)),
            f"batch_sizes must be 1 to {MAX_BATCH_SIZES} increasing integers in "
            f"[1, {MAX_BATCH}]",
        )
        devices = self.devices
        _require(
            type(devices) is tuple
            and bool(devices)
            and devices[0] == "cpu"
            and all(type(device) is str for device in devices)
            and devices == tuple(device for device in DEVICES if device in devices)
            and len(set(devices)) == len(devices),
            f"devices must start with cpu and list each of {DEVICES} once, in order",
        )
        _count(self.cpu_threads, "cpu_threads", 1, MAX_THREADS)
        _count(self.warmup, "warmup", 0, MAX_WARMUP)
        _count(self.repeats, "repeats", MIN_REPEATS, MAX_REPEATS)
        _count(self.max_runtime_seconds, "max_runtime_seconds", 1, MAX_RUNTIME_SECONDS)

    def to_mapping(self) -> dict[str, object]:
        return {
            "batch_sizes": list(self.batch_sizes),
            "devices": list(self.devices),
            "cpu_threads": self.cpu_threads,
            "warmup": self.warmup,
            "repeats": self.repeats,
            "max_runtime_seconds": self.max_runtime_seconds,
        }


@dataclass(frozen=True)
class PriceBasis:
    """What a declared price is: the currency and the API field it copies."""

    currency: Declared
    price_field: Declared

    def __post_init__(self) -> None:
        _require(
            self.currency.value == CURRENCY,
            f"the currency must be {CURRENCY}: each cost row is in USD",
        )
        _require(
            self.price_field.value == PRICE_FIELD,
            f"the price field must be {PRICE_FIELD}, the field each price copies",
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "currency": self.currency.to_mapping(),
            "price_field": self.price_field.to_mapping(),
        }


@dataclass(frozen=True)
class Price:
    """One declared hourly price of a named cloud instance.

    The lab divides the price by tokens per hour that this host measured.
    This host is not that instance, so a cost row shows the arithmetic and
    no cost of the instance.
    """

    key: str
    instance: str
    region: str
    usd_per_hour: Declared
    vcpus: Declared
    gpus: Declared

    def __post_init__(self) -> None:
        _slug(self.key, "a price key")
        _text(self.instance, f"{self.key} instance", 200)
        _slug(self.region, f"{self.key} region")
        try:
            self.usd_per_hour.rate(f"{self.key} usd_per_hour")
            self.vcpus.count(f"{self.key} vcpus", MAX_VCPUS)
        except CollectiveError as error:
            raise ServeLoadError(str(error)) from error
        _count(self.gpus.value, f"{self.key} gpus", 0, MAX_GPUS)

    @property
    def hourly(self) -> Fraction:
        """The declared price as an exact fraction of USD per hour."""

        return self.usd_per_hour.rate(f"{self.key} usd_per_hour")

    def to_mapping(self) -> dict[str, object]:
        return {
            "key": self.key,
            "instance": self.instance,
            "region": self.region,
            "usd_per_hour": self.usd_per_hour.to_mapping(),
            "vcpus": self.vcpus.to_mapping(),
            "gpus": self.gpus.to_mapping(),
        }


@dataclass(frozen=True)
class ServeLoadConfig:
    """Every declared input of the lab and the sweep that it runs."""

    name: str
    statement: str
    model: ModelSpec
    requests: RequestSpec
    load: LoadPlan
    sources: tuple[Source, ...]
    price_basis: PriceBasis
    prices: tuple[Price, ...]

    def __post_init__(self) -> None:
        _slug(self.name, "config name")
        _text(self.statement, "statement", 600)
        _require(
            type(self.model) is ModelSpec
            and type(self.requests) is RequestSpec
            and type(self.load) is LoadPlan
            and type(self.price_basis) is PriceBasis,
            "the config needs a model, requests, a load plan and a price basis",
        )
        _require(
            self.slot_tokens <= self.model.block_size,
            "the longest prompt plus the longest output must fit block_size",
        )
        _require(
            self.load.batch_sizes[-1] <= self.requests.count,
            "a batch size must not exceed the request count",
        )
        keys = [source.key for source in self.sources]
        _require(bool(keys) and len(set(keys)) == len(keys), "sources must not repeat")
        prices = self.prices
        _require(
            type(prices) is tuple
            and 1 <= len(prices) <= MAX_PRICES
            and all(type(price) is Price for price in prices)
            and len({price.key for price in prices}) == len(prices),
            f"prices must hold 1 to {MAX_PRICES} prices with distinct keys",
        )
        cited = {self.price_basis.currency.source, self.price_basis.price_field.source}
        for price in prices:
            cited |= {price.usd_per_hour.source, price.vcpus.source, price.gpus.source}
        missing = sorted(cited - set(keys))
        _require(not missing, f"declared facts cite sources the table lacks: {missing}")
        unused = sorted(set(keys) - cited)
        _require(not unused, f"no declared fact cites these sources: {unused}")

    @property
    def slot_tokens(self) -> int:
        """Tokens one KV slot reserves: the longest prompt and output."""

        return self.requests.max_prompt_tokens + self.requests.max_output_tokens

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "model": self.model.to_mapping(),
            "requests": self.requests.to_mapping(),
            "load": self.load.to_mapping(),
            "sources": {source.key: source.to_mapping() for source in self.sources},
            "price_basis": self.price_basis.to_mapping(),
            "prices": [price.to_mapping() for price in self.prices],
        }

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON mapping, so file layout does not matter."""

        return sha256(canonical_json_bytes(self.to_mapping())).hexdigest()


def _price(value: object) -> Price:
    item = _object(value, _PRICE_FIELDS, "price")
    key = item["key"]
    return Price(
        key=key,
        instance=item["instance"],
        region=item["region"],
        usd_per_hour=_declared(item["usd_per_hour"], f"{key} usd_per_hour"),
        vcpus=_declared(item["vcpus"], f"{key} vcpus"),
        gpus=_declared(item["gpus"], f"{key} gpus"),
    )


def parse_config(value: object) -> ServeLoadConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _object(value, _CONFIG_FIELDS, "config")
    _require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    model = _object(config["model"], _MODEL_FIELDS, "model")
    requests = _object(config["requests"], _REQUEST_FIELDS, "requests")
    load = _object(config["load"], _LOAD_FIELDS, "load")
    for field in ("batch_sizes", "devices"):
        _require(type(load[field]) is list, f"{field} must be a JSON array")
    sources = config["sources"]
    _require(isinstance(sources, Mapping) and sources, "sources must be an object")
    basis = _object(config["price_basis"], _BASIS_FIELDS, "price_basis")
    _require(type(config["prices"]) is list, "prices must be a JSON array")
    try:
        return ServeLoadConfig(
            name=config["name"],
            statement=config["statement"],
            model=ModelSpec(**model),
            requests=RequestSpec(**requests),
            load=LoadPlan(
                **{
                    **load,
                    "batch_sizes": tuple(load["batch_sizes"]),
                    "devices": tuple(load["devices"]),
                }
            ),
            sources=tuple(_source(key, item) for key, item in sources.items()),
            price_basis=PriceBasis(
                currency=_declared(basis["currency"], "price_basis currency"),
                price_field=_declared(basis["price_field"], "price_basis price_field"),
            ),
            prices=tuple(_price(item) for item in config["prices"]),
        )
    except TypeError as error:
        raise ServeLoadError(f"invalid config: {error}") from error


def read_config(path: Path) -> tuple[bytes, ServeLoadConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise ServeLoadError(str(error)) from error
    return payload, parse_config(decoded)


def load_config(path: Path) -> ServeLoadConfig:
    return read_config(path)[1]
