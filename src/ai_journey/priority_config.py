"""The strict config of the priority classes lab.

The config names the recorded Day 87 serve-load report by its repository
path and its SHA-256, the side and metric whose samples give the service
times, the seed and slot of the arrivals and the request count. Then it
gives the replica count of the fleet, the loads, the interactive shares in
percent, the weights of the weighted fair policy, the tolerance of the
conservation check and the percentiles. Every field is required, and no
other field is allowed.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .dispatch_config import (
    CONFIG_LIMIT,
    MAX_REQUESTS,
    NAME,
    DECIMAL,
    _decimals,
    _fields,
    _integer,
    _require,
    percentile_fields,
    service_fields,
    source_fields,
)
from .dispatch_draws import DispatchError
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .kernel_launch_plan import KernelLaunchError
from .priority_classes import checked_share
from .priority_queue import MAX_WEIGHT

__all__ = ["CONFIG_LIMIT", "FIELDS", "PriorityConfig", "load_config", "parse_config"]

MAX_REPLICAS = 16
MAX_ITEMS = 8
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
    "shares",
    "weights",
    "tolerance",
    "percentiles",
}


def _increasing(value: object, label: str) -> tuple[int, ...]:
    _require(
        type(value) is list
        and 1 <= len(value) <= MAX_ITEMS
        and all(type(item) is int for item in value),
        f"{label} must be a list of 1 to {MAX_ITEMS} integers",
    )
    _require(value == sorted(set(value)), f"{label} must be strictly increasing")
    return tuple(value)


@dataclass(frozen=True)
class PriorityConfig:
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
    shares: tuple[int, ...]
    weights: tuple[int, ...]
    tolerance: str
    percentiles: tuple[str, ...]
    config_sha256: str

    @property
    def fleet(self) -> tuple[int, ...]:
        """The slowdown factors of the fleet: each replica has factor 1."""

        return (1,) * self.replicas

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
            "shares": list(self.shares),
            "weights": list(self.weights),
            "tolerance": self.tolerance,
            "percentiles": list(self.percentiles),
        }


def parse_config(value: object) -> PriorityConfig:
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
        all(0 < Fraction(item) < 1 for item in loads),
        "each load must be in (0, 1)",
    )
    shares = _increasing(data["shares"], "shares")
    for share in shares:
        checked_share(share)
    weights = _increasing(data["weights"], "weights")
    _require(
        all(1 <= weight <= MAX_WEIGHT for weight in weights),
        f"each weight must be in [1, {MAX_WEIGHT}]",
    )
    tolerance = data["tolerance"]
    _require(
        type(tolerance) is str
        and DECIMAL.match(tolerance) is not None
        and 0 < Fraction(tolerance) < 1,
        "tolerance must be a decimal string in (0, 1)",
    )
    return PriorityConfig(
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
        shares=shares,
        weights=weights,
        tolerance=tolerance,
        percentiles=percentile_fields(data["percentiles"]),
        config_sha256=canonical_sha256(data),
    )


def load_config(path: Path) -> PriorityConfig:
    """Read and check a config file."""

    try:
        return parse_config(
            loads_strict(
                read_bounded(path, limit=CONFIG_LIMIT, label="config"), label="config"
            )
        )
    except KernelLaunchError as error:
        raise DispatchError(str(error)) from error
