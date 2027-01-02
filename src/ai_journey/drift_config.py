"""The strict config of the speed drift lab.

The config names the recorded Day 87 serve-load report by its repository
path and its SHA-256, the side and metric whose samples give the service
times, the seed and slot of the arrivals and the request count. Then it
gives the scenarios, each with a name and the fleets ``before`` and
``after``, the index of the change request, the loads, the EWMA factors
``alphas``, the probe period of the probed policy and the percentiles.
Every field is required, and no other field is allowed.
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
from .drift_schedule import Scenario, checked_scenario
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .kernel_launch_plan import KernelLaunchError

__all__ = [
    "CONFIG_LIMIT",
    "MAX_SCENARIOS",
    "DriftConfig",
    "load_config",
    "parse_config",
]

MAX_SCENARIOS = 8
FIELDS = {
    "schema_version",
    "name",
    "statement",
    "source",
    "service",
    "seed",
    "slot_ns",
    "requests",
    "scenarios",
    "change_request",
    "loads",
    "alphas",
    "probe_every",
    "percentiles",
}
SCENARIO_FIELDS = {"name", "before", "after"}


def _scenarios(value: object) -> tuple[Scenario, ...]:
    _require(
        type(value) is list and 1 <= len(value) <= MAX_SCENARIOS,
        f"scenarios must be a list of 1 to {MAX_SCENARIOS} scenarios",
    )
    scenarios = []
    for item in value:
        item = _fields(item, SCENARIO_FIELDS, "scenario")
        _require(
            type(item["before"]) is list and type(item["after"]) is list,
            "each fleet of a scenario must be a JSON list",
        )
        scenarios.append(checked_scenario(item["name"], item["before"], item["after"]))
    names = [scenario.name for scenario in scenarios]
    _require(len(set(names)) == len(names), "the scenario names must be distinct")
    return tuple(scenarios)


@dataclass(frozen=True)
class DriftConfig:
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
    scenarios: tuple[Scenario, ...]
    change_request: int
    loads: tuple[str, ...]
    alphas: tuple[str, ...]
    probe_every: int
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
            "scenarios": [
                {
                    "name": scenario.name,
                    "before": list(scenario.before),
                    "after": list(scenario.after),
                }
                for scenario in self.scenarios
            ],
            "change_request": self.change_request,
            "loads": list(self.loads),
            "alphas": list(self.alphas),
            "probe_every": self.probe_every,
            "percentiles": list(self.percentiles),
        }


def parse_config(value: object) -> DriftConfig:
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
    requests = _integer(data["requests"], "requests", 2, MAX_REQUESTS)
    loads = _decimals(data["loads"], "loads")
    _require(
        all(0 < Fraction(item) < 1 for item in loads),
        "the load of each scenario must be in (0, 1)",
    )
    alphas = _decimals(data["alphas"], "alphas")
    _require(
        all(0 < Fraction(item) <= 1 for item in alphas),
        "each alpha must be in (0, 1]",
    )
    return DriftConfig(
        name=data["name"],
        statement=data["statement"],
        source_path=path,
        source_sha256=digest,
        side=side,
        metric=metric,
        seed=_integer(data["seed"], "seed", 0, 2**63 - 1),
        slot_ns=_integer(data["slot_ns"], "slot_ns", 1, 10**9),
        requests=requests,
        scenarios=_scenarios(data["scenarios"]),
        change_request=_integer(
            data["change_request"], "change_request", 1, requests - 1
        ),
        loads=loads,
        alphas=alphas,
        probe_every=_integer(data["probe_every"], "probe_every", 2, requests),
        percentiles=percentile_fields(data["percentiles"]),
        config_sha256=canonical_sha256(data),
    )


def load_config(path: Path) -> DriftConfig:
    """Read and check a config file."""

    try:
        return parse_config(
            loads_strict(
                read_bounded(path, limit=CONFIG_LIMIT, label="config"), label="config"
            )
        )
    except KernelLaunchError as error:
        raise DispatchError(str(error)) from error
