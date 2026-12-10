"""The strict config of the latency tails lab.

The config names one source report by its repository path and its SHA-256,
the metrics and percentiles to report, one confidence level, a declared
latency target for goodput, and a plan grid
of percentiles and levels. The loader reads at most 64 KiB from a regular
file, refuses duplicate keys and non-finite numbers, and needs the exact key
set at each level. Percentiles and levels are decimal strings, so that
99.9 stays exact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath

from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .kernel_launch_plan import KernelLaunchError
from .latency_tails_interval import coverage_level
from .latency_tails_quantiles import LatencyTailsError, percent
from .latency_tails_samples import METRICS

CONFIG_LIMIT = 64 * 1024
FIELDS = {
    "schema_version",
    "name",
    "statement",
    "source",
    "metrics",
    "percentiles",
    "level",
    "slo",
    "plan",
}
SLO_FIELDS = {"ttft_ns", "tpot_ns", "states"}
SOURCE_FIELDS = {"path", "sha256"}
PLAN_FIELDS = {"percentiles", "levels"}
DECIMAL = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LatencyTailsError(message)


def _fields(value: object, expected: set[str], label: str) -> dict:
    _require(type(value) is dict, f"{label} must be a JSON object")
    missing, extra = sorted(expected - set(value)), sorted(set(value) - expected)
    _require(
        not missing and not extra,
        f"{label} fields mismatch: missing={missing}, extra={extra}",
    )
    return value


def _decimals(value: object, label: str, check) -> tuple[str, ...]:
    _require(type(value) is list and value, f"{label} must be a nonempty list")
    _require(
        all(type(item) is str and DECIMAL.match(item) for item in value),
        f"{label} must hold decimal strings",
    )
    for item in value:
        check(item)
    numbers = [Fraction(item) for item in value]
    _require(numbers == sorted(set(numbers)), f"{label} must be strictly increasing")
    return tuple(value)


def _percentile(item: str) -> None:
    _require(percent(item) < 100, "a percentile must be below 100")


@dataclass(frozen=True)
class LatencyTailsConfig:
    name: str
    statement: str
    source_path: str
    source_sha256: str
    metrics: tuple[str, ...]
    percentiles: tuple[str, ...]
    level: str
    slo_ttft_ns: int
    slo_tpot_ns: int
    slo_states: str
    plan_percentiles: tuple[str, ...]
    plan_levels: tuple[str, ...]
    config_sha256: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "name": self.name,
            "statement": self.statement,
            "source": {"path": self.source_path, "sha256": self.source_sha256},
            "metrics": list(self.metrics),
            "percentiles": list(self.percentiles),
            "level": self.level,
            "slo": {
                "ttft_ns": self.slo_ttft_ns,
                "tpot_ns": self.slo_tpot_ns,
                "states": self.slo_states,
            },
            "plan": {
                "percentiles": list(self.plan_percentiles),
                "levels": list(self.plan_levels),
            },
        }


def parse_config(value: object) -> LatencyTailsConfig:
    """Check every field of a decoded config and return the config."""

    data = _fields(value, FIELDS, "config")
    _require(
        type(data["schema_version"]) is int and data["schema_version"] == 1,
        "schema_version must be 1",
    )
    _require(
        type(data["name"]) is str and NAME.match(data["name"]),
        "name must be a lowercase slug",
    )
    _require(
        type(data["statement"]) is str
        and 0 < len(data["statement"]) <= 1000
        and data["statement"].isascii(),
        "statement must be ASCII text of at most 1000 characters",
    )
    source = _fields(data["source"], SOURCE_FIELDS, "source")
    path = source["path"]
    _require(
        type(path) is str and path.endswith(".json"),
        "source path must name a JSON file",
    )
    pure = PurePosixPath(path)
    _require(
        not pure.is_absolute() and ".." not in pure.parts and "\\" not in path,
        "source path must stay inside the repository",
    )
    _require(
        type(source["sha256"]) is str and SHA256.match(source["sha256"]),
        "source sha256 must be 64 lowercase hex digits",
    )
    metrics = data["metrics"]
    _require(
        type(metrics) is list and metrics and all(item in METRICS for item in metrics),
        f"metrics must be taken from {list(METRICS)}",
    )
    _require(len(set(metrics)) == len(metrics), "metrics must not repeat")
    percentiles = _decimals(data["percentiles"], "percentiles", _percentile)
    _require(
        type(data["level"]) is str and DECIMAL.match(data["level"]),
        "level must be a decimal string",
    )
    coverage_level(data["level"])
    slo = _fields(data["slo"], SLO_FIELDS, "slo")
    for key in ("ttft_ns", "tpot_ns"):
        _require(
            type(slo[key]) is int and 0 < slo[key] <= 10**12,
            f"slo {key} must be a positive int",
        )
    _require(
        type(slo["states"]) is str
        and 0 < len(slo["states"]) <= 500
        and slo["states"].isascii(),
        "slo states must be ASCII text of at most 500 characters",
    )
    plan = _fields(data["plan"], PLAN_FIELDS, "plan")
    plan_percentiles = _decimals(plan["percentiles"], "plan percentiles", _percentile)
    plan_levels = _decimals(plan["levels"], "plan levels", coverage_level)
    return LatencyTailsConfig(
        name=data["name"],
        statement=data["statement"],
        source_path=path,
        source_sha256=source["sha256"],
        metrics=tuple(metrics),
        percentiles=percentiles,
        level=data["level"],
        slo_ttft_ns=slo["ttft_ns"],
        slo_tpot_ns=slo["tpot_ns"],
        slo_states=slo["states"],
        plan_percentiles=plan_percentiles,
        plan_levels=plan_levels,
        config_sha256=canonical_sha256(data),
    )


def load_config(path: Path) -> LatencyTailsConfig:
    """Read and check a config file."""

    try:
        return parse_config(
            loads_strict(
                read_bounded(path, limit=CONFIG_LIMIT, label="config"), label="config"
            )
        )
    except KernelLaunchError as error:
        raise LatencyTailsError(str(error)) from error
