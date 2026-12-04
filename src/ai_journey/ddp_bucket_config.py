"""The declared Day 84 plan: check cases, scaling sweep and correctness bound.

Every number that a timed run uses is fixed here before the run starts, so
a report can name the config it came from by digest. The model is the GPT-2
decoder of the earlier DDP lab at a size whose float32 gradients (27.5 MiB)
span every scaling cap: 1 MiB gives many buckets, 100 MiB gives one. The
earlier lab's 120-byte public source holds only three 32-token samples, too
few for these batches, so each step draws seeded token ids instead and the
lab reuses only the earlier rank-sharding rule (``ddp_data.shard_indices``).

Reading is strict: unknown or missing fields, bools for integers and
non-finite numbers are refused with ``DdpBucketError``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from .ddp_bucket_models import parameter_specs
from .ddp_bucket_sim import CapacityConfig, DdpBucketError
from .gpt2_config import GPT2Config, GPT2ConfigError
from .memory_access_plan import canonical_json_bytes
from .memory_access_report_io import read_json_object

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 16 * 1024
MAX_WORLD_SIZE = 4
MAX_RUN_SECONDS = 780
MODES = ("strong", "weak")
MAX_CAPS = 8
MAX_LAYERS = 8
MAX_PARAMETERS = 20_000_000
# A report keeps every raw sample, at about 13 canonical JSON bytes each in
# the pinned run, and must fit the 1 MiB bound of the report writer next to
# the check cases. 50000 samples leave room for both.
MAX_PLANNED_SAMPLES = 50_000
_TOP = {"schema_version", "name", "seed", "model", "check", "scaling", "correctness"}
_CHECK = {"world_size", "bucket_caps_mb", "iterations", "max_runtime_seconds"}
_SCALING = {
    "world_sizes",
    "bucket_caps_mb",
    "strong_global_batch",
    "weak_per_rank_batch",
    "sequence_length",
    "learning_rate",
    "warmup_steps",
    "timed_steps",
    "rounds",
    "allreduce_repeats",
    "max_runtime_seconds",
}
_CORRECTNESS = {"world_sizes", "steps", "global_batch", "max_abs_error"}


def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise DdpBucketError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _real(value: object, name: str, minimum: float, maximum: float) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise DdpBucketError(f"{name} must be a finite float")
    if not minimum < value <= maximum:
        raise DdpBucketError(f"{name} must be in ({minimum}, {maximum}]")
    return value


def _fields(payload: object, expected: set[str], label: str) -> dict:
    if type(payload) is not dict or set(payload) != expected:
        raise DdpBucketError(f"{label} fields do not match")
    return payload


def _worlds(value: object, name: str) -> tuple[int, ...]:
    if type(value) is not list or not value:
        raise DdpBucketError(f"{name} must be a nonempty list")
    worlds = tuple(_integer(item, name, 1, MAX_WORLD_SIZE) for item in value)
    if list(worlds) != sorted(set(worlds)):
        raise DdpBucketError(f"{name} must be increasing and unique")
    return worlds


def _caps(value: object, name: str, *, default: bool) -> tuple[int | None, ...]:
    if type(value) is not list or not value:
        raise DdpBucketError(f"{name} must be a nonempty list")
    if len(value) > MAX_CAPS:
        raise DdpBucketError(f"{name} may name at most {MAX_CAPS} caps")
    caps = tuple(value)
    # The check starts with the default (null) because only the default has
    # a small first bucket; a timed sweep names every cap explicitly.
    explicit = list(caps[1:] if default else caps)
    if (default and caps[0] is not None) or None in explicit:
        raise DdpBucketError(f"{name} must start with one null only for the check")
    for cap in explicit:
        CapacityConfig(cap)
    if explicit != sorted(set(explicit)):
        raise DdpBucketError(f"{name} must be increasing and unique")
    return caps


@dataclass(frozen=True)
class CheckPlan:
    """Real-DDP layout check: every model, every cap, both search settings."""

    world_size: int
    bucket_caps_mb: tuple[int | None, ...]
    iterations: int
    max_runtime_seconds: int

    def __post_init__(self) -> None:
        _integer(self.world_size, "check world_size", 2, MAX_WORLD_SIZE)
        _caps(list(self.bucket_caps_mb), "check bucket_caps_mb", default=True)
        # The rebuild runs in the second forward and the logger reports it in
        # the third, so three iterations is the least that shows both.
        _integer(self.iterations, "check iterations", 3, 8)
        _integer(self.max_runtime_seconds, "check max_runtime_seconds", 10, 300)


@dataclass(frozen=True)
class ScalingPlan:
    """The timed sweep: world sizes x {strong, weak} x caps, in rounds."""

    world_sizes: tuple[int, ...]
    bucket_caps_mb: tuple[int, ...]
    strong_global_batch: int
    weak_per_rank_batch: int
    sequence_length: int
    learning_rate: float
    warmup_steps: int
    timed_steps: int
    rounds: int
    allreduce_repeats: int
    max_runtime_seconds: int

    def __post_init__(self) -> None:
        worlds = _worlds(list(self.world_sizes), "scaling world_sizes")
        if worlds[0] != 1:
            raise DdpBucketError("scaling world_sizes must start at 1 for T1")
        _caps(list(self.bucket_caps_mb), "scaling bucket_caps_mb", default=False)
        _integer(self.strong_global_batch, "strong_global_batch", 1, 256)
        if any(self.strong_global_batch % world for world in worlds):
            raise DdpBucketError("strong_global_batch must divide by every world size")
        _integer(self.weak_per_rank_batch, "weak_per_rank_batch", 1, 64)
        _integer(self.sequence_length, "sequence_length", 1, 1024)
        _real(self.learning_rate, "learning_rate", 0.0, 1.0)
        # Two warmup steps reach the rebuilt buckets; one more steadies them.
        _integer(self.warmup_steps, "warmup_steps", 3, 20)
        _integer(self.timed_steps, "timed_steps", 2, 200)
        _integer(self.rounds, "rounds", 1, 10)
        _integer(self.allreduce_repeats, "allreduce_repeats", 2, 200)
        _integer(self.max_runtime_seconds, "scaling max_runtime_seconds", 10, 780)


@dataclass(frozen=True)
class CorrectnessPlan:
    """DDP against one process on the same global batch, within a float32 bound."""

    world_sizes: tuple[int, ...]
    steps: int
    global_batch: int
    max_abs_error: float

    def __post_init__(self) -> None:
        worlds = _worlds(list(self.world_sizes), "correctness world_sizes")
        _integer(self.steps, "correctness steps", 1, 50)
        _integer(self.global_batch, "correctness global_batch", 1, 256)
        if any(self.global_batch % world for world in worlds):
            raise DdpBucketError("correctness global_batch must divide by every world")
        _real(self.max_abs_error, "max_abs_error", 0.0, 1e-3)


@dataclass(frozen=True)
class DdpBucketConfig:
    """The whole Day 84 plan; ``sha256`` names it in every report."""

    name: str
    seed: int
    model: GPT2Config
    check: CheckPlan
    scaling: ScalingPlan
    correctness: CorrectnessPlan

    def __post_init__(self) -> None:
        if type(self.name) is not str or not 1 <= len(self.name) <= 64:
            raise DdpBucketError("config name must be a short string")
        _integer(self.seed, "seed", 0, 2**31 - 1)
        if not isinstance(self.model, GPT2Config):
            raise DdpBucketError("model must be a GPT2Config")
        if (
            self.model.layer_count > MAX_LAYERS
            or sum(spec.numel for spec in parameter_specs("gpt2", self.model))
            > MAX_PARAMETERS
        ):
            raise DdpBucketError(
                f"model exceeds {MAX_LAYERS} layers or {MAX_PARAMETERS} parameters"
            )
        if planned_samples(self) > MAX_PLANNED_SAMPLES:
            raise DdpBucketError(
                f"the sweep plans more than {MAX_PLANNED_SAMPLES} raw samples, "
                "which the report bound cannot hold"
            )
        if not set(self.correctness.world_sizes) <= set(self.scaling.world_sizes):
            raise DdpBucketError("correctness runs inside scaling launches of its size")
        if self.scaling.sequence_length > self.model.context_length:
            raise DdpBucketError("sequence_length exceeds the model context")
        if (
            self.model.embedding_dropout
            or self.model.attention_dropout
            or (self.model.residual_dropout)
        ):
            raise DdpBucketError("dropout must be zero so every rank computes alike")
        if self.check.max_runtime_seconds + self.scaling.max_runtime_seconds > (
            MAX_RUN_SECONDS
        ):
            raise DdpBucketError(f"the run budget exceeds {MAX_RUN_SECONDS} seconds")

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "seed": self.seed,
            "model": asdict(self.model),
            "check": {
                **asdict(self.check),
                "bucket_caps_mb": list(self.check.bucket_caps_mb),
            },
            "scaling": {
                **asdict(self.scaling),
                "world_sizes": list(self.scaling.world_sizes),
                "bucket_caps_mb": list(self.scaling.bucket_caps_mb),
            },
            "correctness": {
                **asdict(self.correctness),
                "world_sizes": list(self.correctness.world_sizes),
            },
        }

    @property
    def sha256(self) -> str:
        return sha256(canonical_json_bytes(self.to_mapping())).hexdigest()


def planned_samples(config: DdpBucketConfig) -> int:
    """Count the raw samples that a sweep records over all ranks and rounds.

    Each point keeps five series of timed steps and the bucket all-reduces;
    each launch adds the full all-reduces. A run refuses a plan whose report
    could not be written before it starts any rank.
    """

    plan = config.scaling
    point = (
        len(MODES)
        * len(plan.bucket_caps_mb)
        * (5 * plan.timed_steps + plan.allreduce_repeats)
    )
    return plan.rounds * sum(plan.world_sizes) * (point + plan.allreduce_repeats)


def rows_per_rank(config: DdpBucketConfig, mode: str, world_size: int) -> int:
    """Strong scaling splits a fixed global batch; weak keeps rows per rank."""

    if mode == "strong":
        return config.scaling.strong_global_batch // world_size
    if mode == "weak":
        return config.scaling.weak_per_rank_batch
    raise ValueError(f"mode must be one of {MODES}")


def planned_configurations(
    config: DdpBucketConfig, round_index: int
) -> list[tuple[str, int]]:
    """Every (mode, cap) once, rotated by round so drift spreads over all of them."""

    pairs = [(mode, cap) for mode in MODES for cap in config.scaling.bucket_caps_mb]
    shift = round_index % len(pairs)
    return pairs[shift:] + pairs[:shift]


def planned_world_order(config: DdpBucketConfig, round_index: int) -> list[int]:
    """World sizes rotated by round, so no size always runs first or last."""

    worlds = list(config.scaling.world_sizes)
    shift = round_index % len(worlds)
    return worlds[shift:] + worlds[:shift]


def runs_correctness(
    config: DdpBucketConfig, world_size: int, round_index: int
) -> bool:
    """Correctness runs once for each named world size, before round 0 timing."""

    return round_index == 0 and world_size in config.correctness.world_sizes


def config_from_mapping(payload: object) -> DdpBucketConfig:
    """Build a config from parsed JSON; refuse anything the plan does not name."""

    payload = _fields(payload, _TOP, "config")
    if (
        payload["schema_version"] != SCHEMA_VERSION
        or type(payload["schema_version"]) is not int
    ):
        raise DdpBucketError("config schema_version must be 1")
    model = payload["model"]
    if type(model) is not dict or set(model) != set(GPT2Config.__dataclass_fields__):
        raise DdpBucketError("model fields do not match GPT2Config")
    try:
        gpt2 = GPT2Config(**model)
    except (GPT2ConfigError, TypeError) as error:
        raise DdpBucketError(f"model is invalid: {error}") from error
    check = _fields(payload["check"], _CHECK, "check")
    scaling = _fields(payload["scaling"], _SCALING, "scaling")
    correctness = _fields(payload["correctness"], _CORRECTNESS, "correctness")
    return DdpBucketConfig(
        name=payload["name"],
        seed=payload["seed"],
        model=gpt2,
        check=CheckPlan(
            world_size=check["world_size"],
            bucket_caps_mb=_caps(
                check["bucket_caps_mb"], "check bucket_caps_mb", default=True
            ),
            iterations=check["iterations"],
            max_runtime_seconds=check["max_runtime_seconds"],
        ),
        scaling=ScalingPlan(
            world_sizes=_worlds(scaling["world_sizes"], "scaling world_sizes"),
            bucket_caps_mb=_caps(
                scaling["bucket_caps_mb"], "scaling bucket_caps_mb", default=False
            ),
            **{
                key: scaling[key]
                for key in _SCALING - {"world_sizes", "bucket_caps_mb"}
            },
        ),
        correctness=CorrectnessPlan(
            world_sizes=_worlds(correctness["world_sizes"], "correctness world_sizes"),
            steps=correctness["steps"],
            global_batch=correctness["global_batch"],
            max_abs_error=correctness["max_abs_error"],
        ),
    )


def load_config(path: Path) -> DdpBucketConfig:
    """Read one bounded strict JSON config file."""

    try:
        payload = read_json_object(path, max_bytes=MAX_CONFIG_BYTES, label="config")
    except ValueError as error:
        if isinstance(error, DdpBucketError):
            raise
        raise DdpBucketError(str(error)) from error
    return config_from_mapping(payload)
