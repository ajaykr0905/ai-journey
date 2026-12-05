"""Strict, bounded controls for one Day 86 correctness, timing and memory run.

A config names the seed, the digest of the declared plan, the correctness
cases, the timing shapes with the Day 74 controls, the memory mix and the
smallest ratio of median times that calls one side faster. A config made
for other hypotheses names another plan digest and is refused.

A correctness case is ``{"lengths", "head_dim", "inputs", "free_blocks"}``:
a ragged batch, its head dimension, its input distribution and the free
blocks of each pool. Every case runs P1 at each block size and C1. A timing
shape is ``{"batch", "context", "head_dim"}``, a batch of sequences of one
length, because the PyTorch call takes a B x 8 x L x D tensor with no mask.
The memory mix is ``{"sequences", "max_length", "head_dim", "inputs"}``.
Before anything runs, the config is checked as a whole:

- The cases hold a sequence of 1 token, a sequence of 2 to 7 tokens inside
  one partly filled block, a sequence longer than 32 that is not a
  multiple of 32, a sequence of 1000 or more tokens, both head dimensions,
  a ragged case, a case with free blocks and a ``wide_scores`` case.
- A timing shape takes a batch size of the plan, 1, 8 or 32, so each step
  of the plan knows whether it predicts a verdict there.
- The K and V of one copy of a timing shape fit ``MAX_POINT_KV_BYTES``,
  because a point holds four copies on the device at once.
- The repeats are a multiple of the five timed sides, so each side takes
  each position of the rotation equally often.
- The cases, the calls and the bytes fit their bounds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .kernel_metal_benchmark import (
    MAX_RUNTIME_SECONDS,
    MAX_TARGET_BYTES,
    MIN_REPEATS,
    MIN_TARGET_BYTES,
    calls_per_sample,
)
from .kernel_metal_reference import MAX_SEED
from .matmul_tiled_config import ComparisonControls
from .memory_access_benchmark import MAX_REPEATS, MAX_WARMUP
from .memory_access_plan import canonical_json_bytes
from .memory_access_report_io import read_json_object
from .metal_flash_reference import WIDE_SCORES
from .metal_paged_plan import BATCHES, KERNEL_SIDES, SIDES, plan_sha256
from .metal_paged_reference import (
    DISTRIBUTIONS,
    MAX_FREE_BLOCKS,
    MAX_LENGTH,
    MAX_SEQUENCES,
    DecodeLayout,
    dense_layout,
    kv_bytes,
)
from .metal_paged_source import (
    BLOCK_SIZES,
    FLOAT32_BYTES,
    HEAD_DIMS,
    MetalPagedError,
    require_size,
)

CONFIG_SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
MAX_CASES = 8
MAX_SHAPES = 16
MAX_POINT_KV_BYTES = 1 << 28
MAX_MEMORY_KV_BYTES = 1 << 28
MAX_RUN_CALLS = 1 << 16
MAX_RUN_BYTES = 1 << 42
MIN_CHECK_REPEATS = 2
MAX_CHECK_REPEATS = 4
MIN_CHECK_GROUPS = 2
MAX_CHECK_GROUPS = 256
LONG_SEQUENCE = 1000
COMPULSORY = (
    "the bytes that any decode must move, as float32: read K and V of every "
    "token of every head once, read each query row once and write each output "
    "row once"
)

_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FIELDS = {
    "schema_version",
    "name",
    "seed",
    "plan_sha256",
    "correctness",
    "benchmark",
    "memory",
    "comparison",
}
_BENCHMARK_FIELDS = {
    "inputs",
    "shapes",
    "check_groups",
    "warmup",
    "repeats",
    "target_bytes_per_sample",
    "max_runtime_seconds",
}


def _fields(payload: object, expected: set[str], label: str) -> dict[str, object]:
    if type(payload) is not dict or set(payload) != expected:
        raise MetalPagedError(f"{label} fields do not match the schema")
    return payload


def _distribution(value: object) -> str:
    if value not in DISTRIBUTIONS:
        raise MetalPagedError(
            f"inputs must be one of {', '.join(DISTRIBUTIONS)}, not {value!r}"
        )
    return value


def _head_dim(value: object) -> int:
    if type(value) is not int or value not in HEAD_DIMS:
        raise MetalPagedError(f"head_dim must be one of {HEAD_DIMS}")
    return value


def compulsory_bytes(layout: DecodeLayout) -> int:
    """Bytes that any decode must move: K and V once, each q row and o row once."""

    return kv_bytes(layout) + 2 * FLOAT32_BYTES * layout.groups * layout.head_dim


@dataclass(frozen=True)
class PagedCase:
    """One correctness batch: lengths, head dimension, inputs and free blocks."""

    lengths: tuple[int, ...]
    head_dim: int
    inputs: str
    free_blocks: int

    def __post_init__(self) -> None:
        _distribution(self.inputs)
        _head_dim(self.head_dim)
        require_size(self.free_blocks, "free_blocks", 0, MAX_FREE_BLOCKS)
        if self.layout().dense:
            raise MetalPagedError("a correctness case needs two or more lengths")

    def layout(self) -> DecodeLayout:
        """The ragged batch of the case."""

        return DecodeLayout(self.lengths, self.head_dim)

    def to_mapping(self) -> dict[str, object]:
        """Return the case as the config file spells it."""

        return {
            "lengths": list(self.lengths),
            "head_dim": self.head_dim,
            "inputs": self.inputs,
            "free_blocks": self.free_blocks,
        }


@dataclass(frozen=True)
class PagedShape:
    """One timing shape: ``batch`` sequences of ``context`` tokens."""

    batch: int
    context: int
    head_dim: int

    def __post_init__(self) -> None:
        _head_dim(self.head_dim)
        if type(self.batch) is not int or self.batch not in BATCHES:
            raise MetalPagedError(
                f"a timing batch is one of {BATCHES}, the batch sizes of the plan"
            )
        layout = self.layout()
        if kv_bytes(layout) > MAX_POINT_KV_BYTES:
            raise MetalPagedError(
                f"a shape of {kv_bytes(layout)} K and V bytes exceeds "
                f"{MAX_POINT_KV_BYTES}, and a point holds four copies"
            )
        if self.context % max(BLOCK_SIZES):
            raise MetalPagedError("a timing context is a multiple of 32 tokens")

    def layout(self) -> DecodeLayout:
        """The dense batch of the shape."""

        return dense_layout(self.batch, self.context, self.head_dim)

    def to_mapping(self) -> dict[str, int]:
        """Return the shape as the config file spells it."""

        return {"batch": self.batch, "context": self.context, "head_dim": self.head_dim}


@dataclass(frozen=True)
class PagedPoint:
    """One timing point: a shape and its index in the run."""

    index: int
    shape: PagedShape

    def to_mapping(self) -> dict[str, object]:
        """Return the point as a report names it."""

        return {"index": self.index, **self.shape.to_mapping()}


def _require_coverage(cases: tuple[PagedCase, ...]) -> None:
    lengths = [length for case in cases for length in case.lengths]
    blocks = max(BLOCK_SIZES)
    checks = [
        (1 in lengths, "a sequence of 1 token"),
        (
            any(1 < length < min(BLOCK_SIZES) for length in lengths),
            "a sequence of 2 to 7 tokens",
        ),
        (
            any(length > blocks and length % blocks for length in lengths),
            "a sequence longer than 32 that is not a multiple of 32",
        ),
        (
            any(length >= LONG_SEQUENCE for length in lengths),
            f"a sequence of {LONG_SEQUENCE} or more tokens",
        ),
        (
            {case.head_dim for case in cases} == set(HEAD_DIMS),
            "both head dimensions",
        ),
        (any(case.free_blocks for case in cases), "a case with free blocks"),
        (any(case.inputs == WIDE_SCORES for case in cases), "a wide_scores case"),
    ]
    for covered, noun in checks:
        if not covered:
            raise MetalPagedError(f"correctness cases need {noun}")


@dataclass(frozen=True)
class CorrectnessControls:
    """The cases and how many runs measure determinism."""

    cases: tuple[PagedCase, ...]
    repeats: int

    def __post_init__(self) -> None:
        if type(self.cases) is not tuple or not 1 <= len(self.cases) <= MAX_CASES:
            raise MetalPagedError(f"correctness holds 1 to {MAX_CASES} cases")
        if not all(isinstance(case, PagedCase) for case in self.cases):
            raise TypeError("cases must be PagedCase values")
        _require_coverage(self.cases)
        require_size(self.repeats, "repeats", MIN_CHECK_REPEATS, MAX_CHECK_REPEATS)

    def to_mapping(self) -> dict[str, object]:
        """Return the section as the config file spells it."""

        return {
            "cases": [case.to_mapping() for case in self.cases],
            "repeats": self.repeats,
        }


@dataclass(frozen=True)
class TimingControls:
    """The shapes, checked rows, warmups, repeats, batch and budget."""

    inputs: str
    shapes: tuple[PagedShape, ...]
    check_groups: int
    warmup: int
    repeats: int
    target_bytes_per_sample: int
    max_runtime_seconds: int

    def __post_init__(self) -> None:
        _distribution(self.inputs)
        if type(self.shapes) is not tuple or not 1 <= len(self.shapes) <= MAX_SHAPES:
            raise MetalPagedError(f"the benchmark holds 1 to {MAX_SHAPES} shapes")
        if not all(isinstance(shape, PagedShape) for shape in self.shapes):
            raise TypeError("shapes must be PagedShape values")
        if len(set(self.shapes)) != len(self.shapes):
            raise MetalPagedError("each timing shape appears once")
        require_size(
            self.check_groups, "check_groups", MIN_CHECK_GROUPS, MAX_CHECK_GROUPS
        )
        require_size(self.warmup, "warmup", 0, MAX_WARMUP)
        require_size(self.repeats, "repeats", MIN_REPEATS, MAX_REPEATS)
        if self.repeats % len(SIDES):
            raise MetalPagedError(
                f"repeats must be a multiple of the {len(SIDES)} timed sides, so "
                "each side takes each position of the rotation equally often"
            )
        require_size(
            self.target_bytes_per_sample,
            "target_bytes_per_sample",
            MIN_TARGET_BYTES,
            MAX_TARGET_BYTES,
        )
        require_size(
            self.max_runtime_seconds, "max_runtime_seconds", 1, MAX_RUNTIME_SECONDS
        )

    def points(self) -> tuple[PagedPoint, ...]:
        """Every timing point, in the order of the shapes."""

        return tuple(
            PagedPoint(index, shape) for index, shape in enumerate(self.shapes)
        )

    def to_mapping(self) -> dict[str, object]:
        """Return the section as the config file spells it."""

        return {
            "inputs": self.inputs,
            "shapes": [shape.to_mapping() for shape in self.shapes],
            "check_groups": self.check_groups,
            "warmup": self.warmup,
            "repeats": self.repeats,
            "target_bytes_per_sample": self.target_bytes_per_sample,
            "max_runtime_seconds": self.max_runtime_seconds,
        }


@dataclass(frozen=True)
class MemoryControls:
    """The seeded mix of lengths whose KV bytes each side allocates."""

    sequences: int
    max_length: int
    head_dim: int
    inputs: str

    def __post_init__(self) -> None:
        require_size(self.sequences, "sequences", 2, MAX_SEQUENCES)
        require_size(self.max_length, "max_length", 2, MAX_LENGTH)
        _head_dim(self.head_dim)
        _distribution(self.inputs)
        padded = dense_layout(self.sequences, self.max_length, self.head_dim)
        if kv_bytes(padded) > MAX_MEMORY_KV_BYTES:
            raise MetalPagedError(
                f"a padded cache of {kv_bytes(padded)} bytes exceeds "
                f"{MAX_MEMORY_KV_BYTES}"
            )

    def to_mapping(self) -> dict[str, object]:
        """Return the section as the config file spells it."""

        return {
            "sequences": self.sequences,
            "max_length": self.max_length,
            "head_dim": self.head_dim,
            "inputs": self.inputs,
        }


@dataclass(frozen=True)
class MetalPagedConfig:
    """Every control one Day 86 run reads, validated as a whole."""

    name: str
    seed: int
    plan_sha256: str
    correctness: CorrectnessControls
    benchmark: TimingControls
    memory: MemoryControls
    comparison: ComparisonControls

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or _NAME.fullmatch(self.name) is None:
            raise MetalPagedError("config name must be a lowercase slug")
        require_size(self.seed, "seed", 0, MAX_SEED)
        if (
            not isinstance(self.plan_sha256, str)
            or _SHA256.fullmatch(self.plan_sha256) is None
        ):
            raise MetalPagedError("plan_sha256 must be a SHA-256 digest")
        if self.plan_sha256 != plan_sha256():
            raise MetalPagedError(
                "plan_sha256 does not name the declared plan; a config for other "
                "hypotheses cannot run this plan"
            )
        for value, kind in (
            (self.correctness, CorrectnessControls),
            (self.benchmark, TimingControls),
            (self.memory, MemoryControls),
            (self.comparison, ComparisonControls),
        ):
            if not isinstance(value, kind):
                raise TypeError(f"config section must be {kind.__name__}")
        work = self.planned_work()
        for value, limit, label in (
            (work["calls"], MAX_RUN_CALLS, "side calls"),
            (work["compulsory_bytes"], MAX_RUN_BYTES, "compulsory bytes"),
        ):
            if value > limit:
                raise MetalPagedError(
                    f"config needs {value} {label}; the bound is {limit}"
                )

    def planned_work(self) -> dict[str, int]:
        """Count the cases, samples, calls and bytes of the run up front."""

        timing = self.benchmark
        samples = timing.warmup + timing.repeats
        calls = moved = 0
        points = timing.points()
        for point in points:
            work = compulsory_bytes(point.shape.layout())
            batch = calls_per_sample(work, timing.target_bytes_per_sample)
            calls += len(SIDES) * samples * batch
            moved += len(SIDES) * samples * batch * work
        cases = self.correctness.cases
        return {
            "correctness_cases": len(cases),
            "correctness_launches": len(cases)
            * len(KERNEL_SIDES)
            * self.correctness.repeats,
            "benchmark_points": len(points),
            "sides_per_point": len(SIDES),
            "timed_samples": len(SIDES) * len(points) * timing.repeats,
            "calls": calls,
            "compulsory_bytes": moved,
            "memory_sequences": self.memory.sequences,
        }

    def to_mapping(self) -> dict[str, object]:
        """Return the canonical mapping that a report embeds and its digest covers."""

        return {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "name": self.name,
            "seed": self.seed,
            "plan_sha256": self.plan_sha256,
            "correctness": self.correctness.to_mapping(),
            "benchmark": self.benchmark.to_mapping(),
            "memory": self.memory.to_mapping(),
            "comparison": self.comparison.to_mapping(),
        }

    def fingerprint(self) -> str:
        """Bind every control to one SHA-256 digest of its canonical JSON."""

        return sha256(canonical_json_bytes(self.to_mapping())).hexdigest()


def _list(value: object, label: str) -> list[object]:
    if type(value) is not list:
        raise MetalPagedError(f"{label} must be a JSON array")
    return value


def _case(payload: object) -> PagedCase:
    case = _fields(
        payload, {"lengths", "head_dim", "inputs", "free_blocks"}, "correctness case"
    )
    return PagedCase(
        lengths=tuple(_list(case["lengths"], "lengths")),
        head_dim=case["head_dim"],
        inputs=case["inputs"],
        free_blocks=case["free_blocks"],
    )


def _shape(payload: object) -> PagedShape:
    shape = _fields(payload, {"batch", "context", "head_dim"}, "benchmark shape")
    for name in ("batch", "context"):
        require_size(shape[name], name, 1, MAX_LENGTH)
    return PagedShape(shape["batch"], shape["context"], shape["head_dim"])


def _config(payload: object) -> MetalPagedConfig:
    config = _fields(payload, _FIELDS, "config")
    version = config["schema_version"]
    if type(version) is not int or version != CONFIG_SCHEMA_VERSION:
        raise MetalPagedError(f"config schema_version must be {CONFIG_SCHEMA_VERSION}")
    correctness = _fields(config["correctness"], {"cases", "repeats"}, "correctness")
    benchmark = _fields(config["benchmark"], _BENCHMARK_FIELDS, "benchmark")
    memory = _fields(
        config["memory"], {"sequences", "max_length", "head_dim", "inputs"}, "memory"
    )
    comparison = _fields(config["comparison"], {"min_faster_ratio"}, "comparison")
    return MetalPagedConfig(
        name=config["name"],
        seed=config["seed"],
        plan_sha256=config["plan_sha256"],
        correctness=CorrectnessControls(
            cases=tuple(_case(item) for item in _list(correctness["cases"], "cases")),
            repeats=correctness["repeats"],
        ),
        benchmark=TimingControls(
            inputs=benchmark["inputs"],
            shapes=tuple(_shape(item) for item in _list(benchmark["shapes"], "shapes")),
            check_groups=benchmark["check_groups"],
            warmup=benchmark["warmup"],
            repeats=benchmark["repeats"],
            target_bytes_per_sample=benchmark["target_bytes_per_sample"],
            max_runtime_seconds=benchmark["max_runtime_seconds"],
        ),
        memory=MemoryControls(
            sequences=memory["sequences"],
            max_length=memory["max_length"],
            head_dim=memory["head_dim"],
            inputs=memory["inputs"],
        ),
        comparison=ComparisonControls(min_faster_ratio=comparison["min_faster_ratio"]),
    )


def config_from_mapping(payload: object) -> MetalPagedConfig:
    """Parse controls, reporting every contract violation as ``MetalPagedError``.

    The Day 73 to 81 controls raise their own labs' errors; they are
    rewrapped, so a caller catches one type.
    """

    try:
        return _config(payload)
    except MetalPagedError:
        raise
    except (TypeError, ValueError) as error:
        raise MetalPagedError(f"invalid metal-paged config: {error}") from error


def load_config(path: Path) -> MetalPagedConfig:
    """Read one bounded, duplicate-free JSON config file and validate it."""

    try:
        payload = read_json_object(path, max_bytes=MAX_CONFIG_BYTES, label="config")
    except ValueError as error:
        raise MetalPagedError(str(error)) from error
    return config_from_mapping(payload)
