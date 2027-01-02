"""The strict config of the hedged requests lab.

The config names the recorded Day 87 serve-load report by its repository
path and its SHA-256, the side and metric whose samples give the service
times, the seed and slot of the arrivals and the request count. Then it
gives the fleets, the loads of each fleet, the percentiles of the unhedged
sojourn time that give the hedge delays, the modes of the other copy and
the percentiles of the report. Every field is required, and no other field
is allowed.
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
from .hedge_replicas import MODES
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .kernel_launch_plan import KernelLaunchError
from .speeds_config import _fleets

__all__ = ["CONFIG_LIMIT", "HedgeConfig", "load_config", "parse_config"]

FIELDS = {
    "schema_version",
    "name",
    "statement",
    "source",
    "service",
    "seed",
    "slot_ns",
    "requests",
    "fleets",
    "loads",
    "delays",
    "modes",
    "percentiles",
}


def _modes(value: object) -> tuple[str, ...]:
    _require(
        type(value) is list
        and value
        and all(type(item) is str for item in value)
        and [item for item in MODES if item in value] == value,
        f"modes must list some of {list(MODES)} once each, in that order",
    )
    return tuple(value)


@dataclass(frozen=True)
class HedgeConfig:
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
    fleets: tuple[tuple[int, ...], ...]
    loads: tuple[str, ...]
    delays: tuple[str, ...]
    modes: tuple[str, ...]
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
            "fleets": [list(fleet) for fleet in self.fleets],
            "loads": list(self.loads),
            "delays": list(self.delays),
            "modes": list(self.modes),
            "percentiles": list(self.percentiles),
        }


def parse_config(value: object) -> HedgeConfig:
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
    fleets = _fleets(data["fleets"])
    _require(
        all(len(fleet) >= 2 for fleet in fleets),
        "each fleet needs at least two replicas for a hedge",
    )
    loads = _decimals(data["loads"], "loads")
    _require(
        all(0 < Fraction(item) < 1 for item in loads),
        "the load of each fleet must be in (0, 1)",
    )
    delays = percentile_fields(data["delays"])
    _require(
        all(Fraction(item) > 0 for item in delays), "a delay percentile must be > 0"
    )
    return HedgeConfig(
        name=data["name"],
        statement=data["statement"],
        source_path=path,
        source_sha256=digest,
        side=side,
        metric=metric,
        seed=_integer(data["seed"], "seed", 0, 2**63 - 1),
        slot_ns=_integer(data["slot_ns"], "slot_ns", 1, 10**9),
        requests=_integer(data["requests"], "requests", 2, MAX_REQUESTS),
        fleets=fleets,
        loads=loads,
        delays=delays,
        modes=_modes(data["modes"]),
        percentiles=percentile_fields(data["percentiles"]),
        config_sha256=canonical_sha256(data),
    )


def load_config(path: Path) -> HedgeConfig:
    """Read and check a config file."""

    try:
        return parse_config(
            loads_strict(
                read_bounded(path, limit=CONFIG_LIMIT, label="config"), label="config"
            )
        )
    except KernelLaunchError as error:
        raise DispatchError(str(error)) from error
