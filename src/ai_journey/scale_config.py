"""The strict config of the autoscaling lab.

The config names the recorded Day 87 serve-load report by its repository
path and its SHA-256, the side and metric whose samples give the service
times, the seed and the slot of the arrivals. Then it gives the steps of
the offered load, the window after the step up, the static fleets, the
initial fleet of each autoscaler, the check interval, the cooldown and the
bounds, the autoscalers with their signal and thresholds, the warm-up
delays and the percentiles. Every field is required, and no other field is
allowed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from .dispatch_config import (
    CONFIG_LIMIT,
    DECIMAL,
    NAME,
    _fields,
    _integer,
    _require,
    percentile_fields,
    service_fields,
    source_fields,
)
from .dispatch_draws import DispatchError
from .kernel_launch_io import (
    canonical_json_bytes,
    canonical_sha256,
    loads_strict,
    read_bounded,
)
from .kernel_launch_plan import KernelLaunchError
from .scale_policy import Autoscaler, Limits, checked_autoscaler, checked_limits
from .scale_replicas import MAX_REPLICAS
from .scale_schedule import Step, checked_steps

__all__ = [
    "CONFIG_LIMIT",
    "MAX_AUTOSCALERS",
    "ScaleConfig",
    "load_config",
    "parse_config",
]

MAX_AUTOSCALERS = 6
MAX_WARMUPS = 6
MAX_STATIC = 4
MAX_NS = 10**12
FIELDS = {
    "schema_version",
    "name",
    "statement",
    "source",
    "service",
    "seed",
    "slot_ns",
    "steps",
    "window_ns",
    "static_fleets",
    "initial_replicas",
    "limits",
    "autoscalers",
    "warmups_ns",
    "percentiles",
}
STEP_FIELDS = {"duration_ns", "offered"}
STATIC_FIELDS = {"name", "replicas"}
LIMIT_FIELDS = {"interval_ns", "cooldown_ns", "min_replicas", "max_replicas"}
AUTOSCALER_FIELDS = {"name", "signal", "up", "down"}


def _decimal(value: object, label: str) -> Fraction:
    _require(
        type(value) is str and DECIMAL.match(value) is not None,
        f"{label} must be a decimal string",
    )
    return Fraction(value)


def _list(value: object, label: str, high: int) -> list:
    _require(
        type(value) is list and 1 <= len(value) <= high,
        f"{label} must be a list of 1 to {high} items",
    )
    return value


def _distinct(names: list[str], label: str) -> None:
    _require(len(set(names)) == len(names), f"the {label} names must be distinct")


def _steps(value: object, slot_ns: int) -> tuple[Step, ...]:
    _require(type(value) is list, "steps must be a list")
    steps = []
    for item in value:
        item = _fields(item, STEP_FIELDS, "step")
        steps.append(
            Step(
                _integer(item["duration_ns"], "duration_ns", 1, MAX_NS),
                _decimal(item["offered"], "offered"),
            )
        )
    return checked_steps(steps, slot_ns)


def _static(value: object) -> tuple[tuple[str, int], ...]:
    fleets = []
    for item in _list(value, "static_fleets", MAX_STATIC):
        item = _fields(item, STATIC_FIELDS, "static fleet")
        _require(
            type(item["name"]) is str and NAME.match(item["name"]) is not None,
            "a static fleet name must be a lowercase slug",
        )
        fleets.append(
            (item["name"], _integer(item["replicas"], "replicas", 1, MAX_REPLICAS))
        )
    _distinct([name for name, _ in fleets], "static fleet")
    return tuple(fleets)


def _limits(value: object) -> Limits:
    item = _fields(value, LIMIT_FIELDS, "limits")
    return checked_limits(
        item["interval_ns"],
        item["cooldown_ns"],
        item["min_replicas"],
        item["max_replicas"],
    )


def _autoscalers(value: object) -> tuple[Autoscaler, ...]:
    found = []
    for item in _list(value, "autoscalers", MAX_AUTOSCALERS):
        item = _fields(item, AUTOSCALER_FIELDS, "autoscaler")
        found.append(
            checked_autoscaler(
                item["name"],
                item["signal"],
                _decimal(item["up"], "up"),
                _decimal(item["down"], "down"),
            )
        )
    _distinct([item.name for item in found], "autoscaler")
    return tuple(found)


def _warmups(value: object) -> tuple[int, ...]:
    items = _list(value, "warmups_ns", MAX_WARMUPS)
    _require(
        all(type(item) is int and 0 <= item <= MAX_NS for item in items),
        f"each warm-up must be an integer in [0, {MAX_NS}]",
    )
    _require(items == sorted(set(items)), "warmups_ns must be strictly increasing")
    return tuple(items)


@dataclass(frozen=True)
class ScaleConfig:
    """One checked config and the decoded fields that it came from."""

    name: str
    statement: str
    source_path: str
    source_sha256: str
    side: str
    metric: str
    seed: int
    slot_ns: int
    steps: tuple[Step, ...]
    window_ns: int
    static_fleets: tuple[tuple[str, int], ...]
    initial_replicas: int
    limits: Limits
    autoscalers: tuple[Autoscaler, ...]
    warmups_ns: tuple[int, ...]
    percentiles: tuple[str, ...]
    config_sha256: str
    fields: str = field(repr=False)

    def to_mapping(self) -> dict[str, object]:
        """The config as decoded, with each decimal text as it was written."""

        return json.loads(self.fields)


def parse_config(value: object) -> ScaleConfig:
    """Check every field of a decoded config and return the config."""

    data = _fields(value, FIELDS, "config")
    _require(
        type(data["schema_version"]) is int and data["schema_version"] == 1,
        "schema_version must be 1",
    )
    _require(
        type(data["name"]) is str and NAME.match(data["name"]) is not None,
        "name must be a lowercase slug",
    )
    _require(
        type(data["statement"]) is str
        and 0 < len(data["statement"]) <= 1000
        and data["statement"].isascii(),
        "statement must be ASCII text of at most 1000 characters",
    )
    path, digest = source_fields(data["source"])
    side, metric = service_fields(data["service"])
    slot_ns = _integer(data["slot_ns"], "slot_ns", 1, 10**9)
    steps = _steps(data["steps"], slot_ns)
    limits = _limits(data["limits"])
    initial = _integer(
        data["initial_replicas"],
        "initial_replicas",
        limits.min_replicas,
        limits.max_replicas,
    )
    return ScaleConfig(
        name=data["name"],
        statement=data["statement"],
        source_path=path,
        source_sha256=digest,
        side=side,
        metric=metric,
        seed=_integer(data["seed"], "seed", 0, 2**63 - 1),
        slot_ns=slot_ns,
        steps=steps,
        window_ns=_integer(data["window_ns"], "window_ns", 1, MAX_NS),
        static_fleets=_static(data["static_fleets"]),
        initial_replicas=initial,
        limits=limits,
        autoscalers=_autoscalers(data["autoscalers"]),
        warmups_ns=_warmups(data["warmups_ns"]),
        percentiles=percentile_fields(data["percentiles"]),
        config_sha256=canonical_sha256(data),
        fields=canonical_json_bytes(data).decode("ascii"),
    )


def load_config(path: Path) -> ScaleConfig:
    """Read and check a config file."""

    try:
        return parse_config(
            loads_strict(
                read_bounded(path, limit=CONFIG_LIMIT, label="config"), label="config"
            )
        )
    except KernelLaunchError as error:
        raise DispatchError(str(error)) from error
