"""Strict loader of the declared inputs of the Day 83 gloo all-reduce lab.

``config/day-83-gloo-allreduce.json`` declares the run and the facts that the
code uses. The run part names the world sizes, the loopback address, the
size sweep, the warmup and timed iterations and the time limits. The
declared part follows the Day 82 pattern: each fact has its value, the
status ``declared``, a source page and the words that the page states:

- the bus bandwidth factor ``2(n-1)/n`` and the model ``a + b*S`` come from
  the nccl-tests performance page;
- the ring algorithm and the 1 MiB segment limit come from the gloo source
  at the commit that PyTorch v2.15.0 pins;
- ``GLOO_SOCKET_IFNAME`` comes from the PyTorch distributed page.

The code implements the factor, the model and the variable itself, so the
loader refuses any other value for them: a config cannot claim a formula
that the code does not apply. The loader also refuses a missing or unknown
field at every level, a bool as an integer, a URL that is not https, a
source that the table does not name, a sweep that does not end on its
maximum, an input rule whose sums could round in float32, and a sweep whose
sealed report could be larger than the report writer accepts. Thus a run
cannot finish and then fail on the size of its own report.

Nothing here imports torch, so the verifier can load a config on any host.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .memory_access_plan import canonical_json_bytes
from .memory_access_report_io import MAX_REPORT_BYTES

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
BACKEND = "gloo"
ADDRESS = "127.0.0.1"
DTYPE = "float32"
OP = "sum"
ELEMENT_BYTES = 4
BUS_FACTOR = "2(n-1)/n"
TIME_MODEL = "a + b*S"
ALGORITHM = "ring"
INTERFACE_VARIABLE = "GLOO_SOCKET_IFNAME"
DECLARED_KEYS = (
    "bus_factor",
    "time_model",
    "algorithm",
    "max_segment_bytes",
    "interface_variable",
)
MIN_WORLD_SIZE = 2
MAX_WORLD_SIZE = 16
MAX_WORLDS = 8
MAX_SIZES = 16
MIN_SIZES = 3
MAX_MESSAGE_BYTES = 1 << 28
MAX_TENSOR_BYTES = 4 << 30
MAX_WARMUP = 50
MIN_ITERATIONS = 3
MAX_ITERATIONS = 200
MAX_PERIOD = 1 << 20
MAX_RUNTIME_SECONDS = 900
FLOAT32_EXACT = 1 << 24
# Each rank holds its input, its work buffer and the expected sum.
BUFFERS_PER_RANK = 3
# Upper bounds of the canonical JSON bytes of the parts of one report, each
# with the comma after it. A run ends within its budget of at most 900 s, so
# every time that it records is an integer of at most 12 digits, and a float
# takes at most 24 characters.
_TIME_BYTES = 13
_FLOAT_BYTES = 25
_DIGEST_BYTES = 67
_RANK_BYTES = 128
_SIZE_BYTES = 1024
_WORLD_BYTES = 4096
_REPORT_BYTES = 16384
INPUT_RULE = (
    "rank r holds float32 (r + 1) * (1 + i mod P) at element i, so the sum "
    "over n ranks is n(n+1)/2 * (1 + i mod P); every partial sum is an "
    "integer below 2^24, so each order of the float32 additions gives the "
    "exact sum"
)
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "sources",
    "declared",
    "launch",
    "benchmark",
    "ring_check",
}
_SOURCE_FIELDS = {"title", "url", "read_on"}
_DECLARED_FIELDS = {"value", "status", "source", "states"}
_LAUNCH_FIELDS = {
    "world_sizes",
    "address",
    "threads_per_rank",
    "collective_timeout_seconds",
    "world_timeout_seconds",
    "shutdown_grace_seconds",
}
_BENCHMARK_FIELDS = {
    "dtype",
    "op",
    "min_bytes",
    "max_bytes",
    "step_factor",
    "warmup",
    "iterations",
    "input_period",
    "max_runtime_seconds",
}
_RING_FIELDS = {"reference_world_size", "tolerance"}
_PINNED = {
    "bus_factor": BUS_FACTOR,
    "time_model": TIME_MODEL,
    "algorithm": ALGORITHM,
    "interface_variable": INTERFACE_VARIABLE,
}
_DIGEST_CHUNK = 1 << 20


class GlooAllreduceError(ValueError):
    """Raised when a Day 83 input, run or report breaks its contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GlooAllreduceError(message)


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
        raise GlooAllreduceError(str(error)) from error


@dataclass(frozen=True)
class Source:
    """One public page that a declared fact cites."""

    key: str
    title: str
    url: str
    read_on: str

    def __post_init__(self) -> None:
        _slug(self.key, "a source key")
        _text(self.title, f"{self.key} title", 160)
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
    """One declared fact: its value, its status, its source and its words."""

    key: str
    value: object
    status: str
    source: str
    states: str

    def __post_init__(self) -> None:
        _require(self.key in DECLARED_KEYS, f"declared key must be in {DECLARED_KEYS}")
        _require(self.status == "declared", f"{self.key} status must be declared")
        _slug(self.source, f"{self.key} source")
        _text(self.states, f"{self.key} states")
        if self.key in _PINNED:
            _require(
                self.value == _PINNED[self.key],
                f"{self.key} must be {_PINNED[self.key]!r}: the code applies it",
            )
        else:
            _count(self.value, self.key, ELEMENT_BYTES, 1 << 30)
            _require(
                self.value % ELEMENT_BYTES == 0,
                f"{self.key} must be a multiple of {ELEMENT_BYTES} bytes",
            )

    def to_mapping(self) -> dict[str, object]:
        return {
            "value": self.value,
            "status": self.status,
            "source": self.source,
            "states": self.states,
        }


@dataclass(frozen=True)
class LaunchPlan:
    """The worlds of local processes and the time limits that stop them.

    ``address`` declares the loopback address, and the loader refuses any
    other. No rank receives it: the ranks meet through a file, and the gloo
    sockets bind the address of the interface that ``GLOO_SOCKET_IFNAME``
    names.
    """

    world_sizes: tuple[int, ...]
    address: str
    threads_per_rank: int
    collective_timeout_seconds: int
    world_timeout_seconds: int
    shutdown_grace_seconds: int

    def __post_init__(self) -> None:
        sizes = self.world_sizes
        _require(
            type(sizes) is tuple
            and 1 <= len(sizes) <= MAX_WORLDS
            and all(
                type(size) is int and MIN_WORLD_SIZE <= size <= MAX_WORLD_SIZE
                for size in sizes
            )
            and list(sizes) == sorted(set(sizes)),
            f"world_sizes must be 1 to {MAX_WORLDS} increasing integers in "
            f"[{MIN_WORLD_SIZE}, {MAX_WORLD_SIZE}]",
        )
        _require(
            self.address == ADDRESS,
            f"address must be {ADDRESS}: the lab runs on the loopback interface only",
        )
        _count(self.threads_per_rank, "threads_per_rank", 1, 4)
        _count(self.collective_timeout_seconds, "collective_timeout_seconds", 1, 600)
        _count(self.world_timeout_seconds, "world_timeout_seconds", 1, 900)
        _count(self.shutdown_grace_seconds, "shutdown_grace_seconds", 1, 60)

    def to_mapping(self) -> dict[str, object]:
        return {
            "world_sizes": list(self.world_sizes),
            "address": self.address,
            "threads_per_rank": self.threads_per_rank,
            "collective_timeout_seconds": self.collective_timeout_seconds,
            "world_timeout_seconds": self.world_timeout_seconds,
            "shutdown_grace_seconds": self.shutdown_grace_seconds,
        }


@dataclass(frozen=True)
class SweepPlan:
    """The float32 sum sweep of nccl-tests ``all_reduce_perf -b -e -f``."""

    dtype: str
    op: str
    min_bytes: int
    max_bytes: int
    step_factor: int
    warmup: int
    iterations: int
    input_period: int
    max_runtime_seconds: int

    def __post_init__(self) -> None:
        _require(self.dtype == DTYPE, f"dtype must be {DTYPE}")
        _require(self.op == OP, f"op must be {OP}")
        _count(self.min_bytes, "min_bytes", ELEMENT_BYTES, MAX_MESSAGE_BYTES)
        _count(self.max_bytes, "max_bytes", ELEMENT_BYTES, MAX_MESSAGE_BYTES)
        _require(
            self.min_bytes % ELEMENT_BYTES == 0,
            f"min_bytes must be a multiple of {ELEMENT_BYTES}",
        )
        _count(self.step_factor, "step_factor", 2, 1 << 10)
        _count(self.warmup, "warmup", 0, MAX_WARMUP)
        _count(self.iterations, "iterations", MIN_ITERATIONS, MAX_ITERATIONS)
        _count(self.input_period, "input_period", 2, MAX_PERIOD)
        _count(self.max_runtime_seconds, "max_runtime_seconds", 1, MAX_RUNTIME_SECONDS)
        sizes = [self.min_bytes]
        while sizes[-1] < self.max_bytes:
            sizes.append(sizes[-1] * self.step_factor)
        _require(
            sizes[-1] == self.max_bytes,
            "max_bytes must be min_bytes times a power of step_factor",
        )
        _require(
            MIN_SIZES <= len(sizes) <= MAX_SIZES,
            f"the sweep must hold {MIN_SIZES} to {MAX_SIZES} sizes, so each world "
            "has a fit with residuals",
        )

    def sizes(self) -> tuple[int, ...]:
        """Return the message sizes in bytes: min_bytes times each power of the step."""

        sizes = [self.min_bytes]
        while sizes[-1] < self.max_bytes:
            sizes.append(sizes[-1] * self.step_factor)
        return tuple(sizes)

    def to_mapping(self) -> dict[str, object]:
        return {
            "dtype": self.dtype,
            "op": self.op,
            "min_bytes": self.min_bytes,
            "max_bytes": self.max_bytes,
            "step_factor": self.step_factor,
            "warmup": self.warmup,
            "iterations": self.iterations,
            "input_period": self.input_period,
            "max_runtime_seconds": self.max_runtime_seconds,
        }


@dataclass(frozen=True)
class RingCheck:
    """The world whose fit fixes the ring parameters, and the agreement bound."""

    reference_world_size: int
    tolerance: float

    def __post_init__(self) -> None:
        _count(
            self.reference_world_size,
            "reference_world_size",
            MIN_WORLD_SIZE,
            MAX_WORLD_SIZE,
        )
        _require(
            type(self.tolerance) is float and 0.0 < self.tolerance <= 1.0,
            "tolerance must be a JSON number in (0, 1]",
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "reference_world_size": self.reference_world_size,
            "tolerance": self.tolerance,
        }


@dataclass(frozen=True)
class GlooConfig:
    """Every declared input of the lab and the sweep that it runs."""

    name: str
    statement: str
    sources: tuple[Source, ...]
    declared: tuple[Declared, ...]
    launch: LaunchPlan
    benchmark: SweepPlan
    ring_check: RingCheck

    def __post_init__(self) -> None:
        _slug(self.name, "config name")
        _text(self.statement, "statement", 600)
        keys = [source.key for source in self.sources]
        _require(bool(keys) and len(set(keys)) == len(keys), "sources must not repeat")
        _require(
            tuple(item.key for item in self.declared) == DECLARED_KEYS,
            f"declared must hold {DECLARED_KEYS} in order",
        )
        missing = sorted({item.source for item in self.declared} - set(keys))
        _require(not missing, f"declared facts cite sources the table lacks: {missing}")
        _require(
            self.ring_check.reference_world_size in self.launch.world_sizes,
            "reference_world_size must be one of the world sizes",
        )
        largest = self.launch.world_sizes[-1]
        _require(
            largest * (largest + 1) // 2 * self.benchmark.input_period < FLOAT32_EXACT,
            "the largest expected sum must stay below 2^24 to be exact in float32",
        )
        _require(
            largest * BUFFERS_PER_RANK * self.benchmark.max_bytes <= MAX_TENSOR_BYTES,
            "the largest world would hold more than 4 GiB of tensors",
        )
        # The writer adds a newline to the canonical bytes of the report.
        _require(
            self.report_bytes_bound() < MAX_REPORT_BYTES,
            f"the report of this sweep could be larger than the {MAX_REPORT_BYTES} "
            "bytes that the report writer accepts: declare fewer worlds, sizes or "
            "iterations",
        )

    def report_bytes_bound(self) -> int:
        """An upper bound of the canonical JSON bytes of a report of this config.

        The raw samples set the size: each rank keeps one time for each timed
        iteration of each size, and the report keeps the maximum over the
        ranks of each iteration. Each other part has a fixed bound, and the
        report holds the config itself.
        """

        sizes = len(self.benchmark.sizes())
        iterations = self.benchmark.iterations
        total = _REPORT_BYTES + len(canonical_json_bytes(self.to_mapping()))
        for ranks in self.launch.world_sizes:
            per_size = (
                _SIZE_BYTES
                + (ranks + 1) * iterations * _TIME_BYTES
                + ranks * (_TIME_BYTES + _DIGEST_BYTES + 3)
                + 3 * _FLOAT_BYTES
            )
            total += _WORLD_BYTES + ranks * _RANK_BYTES + sizes * per_size
        return total

    def fact(self, key: str) -> Declared:
        """Return one declared fact by its key."""

        _require(key in DECLARED_KEYS, f"no declared fact {key!r}")
        return self.declared[DECLARED_KEYS.index(key)]

    @property
    def max_segment_bytes(self) -> int:
        return int(self.fact("max_segment_bytes").value)

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "sources": {source.key: source.to_mapping() for source in self.sources},
            "declared": {item.key: item.to_mapping() for item in self.declared},
            "launch": self.launch.to_mapping(),
            "benchmark": self.benchmark.to_mapping(),
            "ring_check": self.ring_check.to_mapping(),
        }

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON mapping, so file layout does not matter."""

        return sha256(canonical_json_bytes(self.to_mapping())).hexdigest()


def parse_config(value: object) -> GlooConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _object(value, _CONFIG_FIELDS, "config")
    _require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    sources = config["sources"]
    _require(isinstance(sources, Mapping) and sources, "sources must be an object")
    declared = _object(config["declared"], set(DECLARED_KEYS), "declared")
    launch = _object(config["launch"], _LAUNCH_FIELDS, "launch")
    benchmark = _object(config["benchmark"], _BENCHMARK_FIELDS, "benchmark")
    ring = _object(config["ring_check"], _RING_FIELDS, "ring_check")
    _require(type(launch["world_sizes"]) is list, "world_sizes must be a JSON array")
    try:
        return GlooConfig(
            name=config["name"],
            statement=config["statement"],
            sources=tuple(
                Source(key, **_object(item, _SOURCE_FIELDS, f"source {key}"))
                for key, item in sources.items()
            ),
            declared=tuple(
                Declared(
                    key, **_object(declared[key], _DECLARED_FIELDS, f"declared {key}")
                )
                for key in DECLARED_KEYS
            ),
            launch=LaunchPlan(
                **{**launch, "world_sizes": tuple(launch["world_sizes"])}
            ),
            benchmark=SweepPlan(**benchmark),
            ring_check=RingCheck(**ring),
        )
    except TypeError as error:
        raise GlooAllreduceError(f"invalid config: {error}") from error


def read_config(path: Path) -> tuple[bytes, GlooConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise GlooAllreduceError(str(error)) from error
    return payload, parse_config(decoded)


def load_config(path: Path) -> GlooConfig:
    return read_config(path)[1]


def expected_total(world_size: int) -> int:
    """The factor n(n+1)/2 that the summed pattern carries."""

    _count(world_size, "world_size", MIN_WORLD_SIZE, MAX_WORLD_SIZE)
    return world_size * (world_size + 1) // 2


def expected_sha256(world_size: int, elements: int, period: int) -> str:
    """SHA-256 of the little-endian float32 bytes of the exact expected sum.

    The digest is built in chunks, so a 64 MiB message never needs a second
    64 MiB copy on the host that checks it.
    """

    total = expected_total(world_size)
    _count(elements, "elements", 1, MAX_MESSAGE_BYTES // ELEMENT_BYTES)
    _count(period, "input_period", 2, MAX_PERIOD)
    digest = sha256()
    for start in range(0, elements, _DIGEST_CHUNK):
        index = numpy.arange(
            start, min(elements, start + _DIGEST_CHUNK), dtype=numpy.int64
        )
        values = ((index % period + 1) * total).astype("<f4")
        digest.update(values.tobytes())
    return digest.hexdigest()


def ring_segments(
    nbytes: int, world_size: int, max_segment_bytes: int
) -> dict[str, int]:
    """Return the segment count and size that gloo's ring picks for a message.

    This copies the rule in gloo ``allreduce.cc`` at the pinned commit: at
    least two segments for each rank, rounded up to a multiple of the world
    size, each at most the declared maximum. It is a model of the source,
    not an observation of the run.
    """

    _count(nbytes, "bytes", ELEMENT_BYTES, MAX_MESSAGE_BYTES)
    _count(world_size, "world_size", MIN_WORLD_SIZE, MAX_WORLD_SIZE)
    _count(max_segment_bytes, "max_segment_bytes", ELEMENT_BYTES, 1 << 30)
    limit = ELEMENT_BYTES * max(1, max_segment_bytes // ELEMENT_BYTES)
    wanted = max(-(-nbytes // limit), 2 * world_size)
    segments = -(-wanted // world_size) * world_size
    per_segment = -(-nbytes // segments)
    size = -(-per_segment // ELEMENT_BYTES) * ELEMENT_BYTES
    return {"segments": segments, "segment_bytes": size}
