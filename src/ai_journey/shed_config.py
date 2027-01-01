"""The strict config of the load shedding lab.

The config names the recorded Day 87 serve-load report by its repository
path and its SHA-256, the side and metric whose samples give the service
times, the seed and slot of the arrivals, the request count and the
replica count. Then it gives the offered loads, the bounds of the bounded
queue policy, the limits of the global limit policy, the SLO in ns and the
percentiles. Every field is required, and no other field is allowed.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .dispatch_config import (
    CONFIG_LIMIT,
    MAX_REQUESTS,
    NAME,
    _decimals,
    _fields,
    _integer,
    _require,
    percentile_fields,
    service_fields,
    source_fields,
)
from .dispatch_draws import DispatchError
from .dispatch_replicas import MAX_REPLICAS
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .kernel_launch_plan import KernelLaunchError
from .shed_schedule import MAX_LOAD

__all__ = ["CONFIG_LIMIT", "MAX_LIMITS", "ShedConfig", "load_config", "parse_config"]

MAX_LIMITS = 8
MAX_LIMIT = 10**6
FIELDS = {
    "schema_version",
    "name",
    "statement",
    "source",
    "service",
    "seed",
    "slot_ns",
    "requests",
    "replicas",
    "loads",
    "queue_bounds",
    "global_limits",
    "slo_ns",
    "percentiles",
}


def _limits(value: object, label: str) -> tuple[int, ...]:
    _require(
        type(value) is list and 1 <= len(value) <= MAX_LIMITS,
        f"{label} must be a list of 1 to {MAX_LIMITS} integers",
    )
    found = tuple(_integer(item, label, 1, MAX_LIMIT) for item in value)
    _require(
        list(found) == sorted(set(found)), f"{label} must be strictly increasing"
    )
    return found


@dataclass(frozen=True)
class ShedConfig:
    """One checked config."""

    name: str
    statement: str
    source_path: str
    source_sha256: str
    side: str
    metric: str
    seed: int
    slot_ns: int
    requests: int
    replicas: int
    loads: tuple[str, ...]
    queue_bounds: tuple[int, ...]
    global_limits: tuple[int, ...]
    slo_ns: int
    percentiles: tuple[str, ...]
    config_sha256: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "name": self.name,
            "statement": self.statement,
            "source": {"path": self.source_path, "sha256": self.source_sha256},
            "service": {"side": self.side, "metric": self.metric},
            "seed": self.seed,
            "slot_ns": self.slot_ns,
            "requests": self.requests,
            "replicas": self.replicas,
            "loads": list(self.loads),
            "queue_bounds": list(self.queue_bounds),
            "global_limits": list(self.global_limits),
            "slo_ns": self.slo_ns,
            "percentiles": list(self.percentiles),
        }


def parse_config(value: object) -> ShedConfig:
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
    loads = _decimals(data["loads"], "loads")
    _require(
        all(0 < Fraction(item) <= MAX_LOAD for item in loads),
        f"each load must be in (0, {MAX_LOAD}]",
    )
    _require(
        [Fraction(item) for item in loads] == sorted({Fraction(i) for i in loads}),
        "loads must be strictly increasing",
    )
    return ShedConfig(
        name=data["name"],
        statement=data["statement"],
        source_path=path,
        source_sha256=digest,
        side=side,
        metric=metric,
        seed=_integer(data["seed"], "seed", 0, 2**63 - 1),
        slot_ns=_integer(data["slot_ns"], "slot_ns", 1, 10**9),
        requests=_integer(data["requests"], "requests", 2, MAX_REQUESTS),
        replicas=_integer(data["replicas"], "replicas", 1, MAX_REPLICAS),
        loads=loads,
        queue_bounds=_limits(data["queue_bounds"], "queue_bounds"),
        global_limits=_limits(data["global_limits"], "global_limits"),
        slo_ns=_integer(data["slo_ns"], "slo_ns", 1, 10**12),
        percentiles=percentile_fields(data["percentiles"]),
        config_sha256=canonical_sha256(data),
    )


def load_config(path: Path) -> ShedConfig:
    """Read and check a config file."""

    try:
        return parse_config(
            loads_strict(
                read_bounded(path, limit=CONFIG_LIMIT, label="config"), label="config"
            )
        )
    except KernelLaunchError as error:
        raise DispatchError(str(error)) from error
