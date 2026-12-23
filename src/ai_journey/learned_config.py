"""The strict config of the learned speeds lab.

The config has every field of the replica speeds config and one more: the
list ``alphas`` of the EWMA factors that the balancer uses. Each alpha is a
decimal string in ``(0, 1]``, and the list must increase. The speeds config
parser checks the other fields. Every field is required, and no other
field is allowed.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .dispatch_config import CONFIG_LIMIT, _decimals, _fields, _require
from .dispatch_draws import DispatchError
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .kernel_launch_plan import KernelLaunchError
from .speeds_config import FIELDS as SPEEDS_FIELDS
from .speeds_config import parse_config as parse_speeds_config

__all__ = ["CONFIG_LIMIT", "LearnedConfig", "load_config", "parse_config"]

FIELDS = SPEEDS_FIELDS | {"alphas"}


@dataclass(frozen=True)
class LearnedConfig:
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
    alphas: tuple[str, ...]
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
            "alphas": list(self.alphas),
            "percentiles": list(self.percentiles),
        }


def parse_config(value: object) -> LearnedConfig:
    """Check every field of a decoded config and return the config."""

    data = _fields(value, FIELDS, "config")
    alphas = _decimals(data["alphas"], "alphas")
    _require(
        all(0 < Fraction(item) <= 1 for item in alphas),
        "each alpha must be in (0, 1]",
    )
    speeds = parse_speeds_config(
        {key: item for key, item in data.items() if key != "alphas"}
    )
    return LearnedConfig(
        name=speeds.name,
        statement=speeds.statement,
        source_path=speeds.source_path,
        source_sha256=speeds.source_sha256,
        side=speeds.side,
        metric=speeds.metric,
        seed=speeds.seed,
        slot_ns=speeds.slot_ns,
        requests=speeds.requests,
        fleets=speeds.fleets,
        loads=speeds.loads,
        alphas=alphas,
        percentiles=speeds.percentiles,
        config_sha256=canonical_sha256(data),
    )


def load_config(path: Path) -> LearnedConfig:
    """Read and check a config file."""

    try:
        return parse_config(
            loads_strict(
                read_bounded(path, limit=CONFIG_LIMIT, label="config"), label="config"
            )
        )
    except KernelLaunchError as error:
        raise DispatchError(str(error)) from error
