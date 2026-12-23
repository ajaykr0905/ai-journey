"""The strict config of the replica dispatch lab.

The config names one recorded Day 87 serve-load report by its repository
path and its SHA-256, the side and metric whose samples give the service
times, the seed and slot of the arrivals, the request count, the replica
counts, the load of each replica, the refresh periods of the stale board
and the percentiles. Every field is required, and no other field is
allowed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath

from .dispatch_draws import DispatchError
from .dispatch_replicas import MAX_REPLICAS
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .kernel_launch_plan import KernelLaunchError
from .latency_tails_quantiles import LatencyTailsError, percent
from .latency_tails_samples import METRICS

CONFIG_LIMIT = 64 * 1024
MAX_REQUESTS = 5000
MAX_REFRESH_NS = 10**12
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
    "refresh_ns",
    "percentiles",
}
SOURCE_FIELDS = {"path", "sha256"}
SERVICE_FIELDS = {"side", "metric"}
DECIMAL = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DispatchError(message)


def _fields(value: object, expected: set[str], label: str) -> dict:
    _require(type(value) is dict, f"{label} must be a JSON object")
    missing, extra = sorted(expected - set(value)), sorted(set(value) - expected)
    _require(
        not missing and not extra,
        f"{label} fields mismatch: missing={missing}, extra={extra}",
    )
    return value


def _decimals(value: object, label: str) -> tuple[str, ...]:
    _require(type(value) is list and value, f"{label} must be a nonempty list")
    _require(
        all(type(item) is str and DECIMAL.match(item) for item in value),
        f"{label} must hold decimal strings",
    )
    numbers = [Fraction(item) for item in value]
    _require(numbers == sorted(set(numbers)), f"{label} must be strictly increasing")
    return tuple(value)


def _integer(value: object, label: str, low: int, high: int) -> int:
    _require(
        type(value) is int and low <= value <= high,
        f"{label} must be an integer in [{low}, {high}]",
    )
    return value


def source_fields(value: object) -> tuple[str, str]:
    """The path and the SHA-256 of the recorded source report."""

    source = _fields(value, SOURCE_FIELDS, "source")
    path = source["path"]
    _require(
        type(path) is str and path.endswith(".json"),
        "source path must name a JSON file",
    )
    pure = PurePosixPath(path)
    _require(
        not pure.is_absolute() and ".." not in pure.parts and "\\" not in path,
        "source path must be relative, inside the repository",
    )
    _require(
        type(source["sha256"]) is str and SHA256.match(source["sha256"]) is not None,
        "source sha256 must be 64 lowercase hex digits",
    )
    return path, source["sha256"]


def service_fields(value: object) -> tuple[str, str]:
    """The side and the metric whose samples give the service times."""

    service = _fields(value, SERVICE_FIELDS, "service")
    _require(
        type(service["side"]) is str and NAME.match(service["side"]) is not None,
        "service side must be a lowercase slug",
    )
    _require(service["metric"] in METRICS, f"service metric must be one of {METRICS}")
    return service["side"], service["metric"]


def percentile_fields(value: object) -> tuple[str, ...]:
    """Strictly increasing decimal percentiles, each below 100."""

    percentiles = _decimals(value, "percentiles")
    try:
        _require(
            all(percent(item) < 100 for item in percentiles),
            "a percentile must be below 100",
        )
    except LatencyTailsError as error:
        raise DispatchError(str(error)) from error
    return percentiles


@dataclass(frozen=True)
class DispatchConfig:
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
    replicas: tuple[int, ...]
    loads: tuple[str, ...]
    refresh_ns: tuple[int, ...]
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
            "replicas": list(self.replicas),
            "loads": list(self.loads),
            "refresh_ns": list(self.refresh_ns),
            "percentiles": list(self.percentiles),
        }


def parse_config(value: object) -> DispatchConfig:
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
    replicas = data["replicas"]
    _require(
        type(replicas) is list
        and replicas
        and all(type(item) is int and 1 <= item <= MAX_REPLICAS for item in replicas),
        f"replicas must be a nonempty list of integers in [1, {MAX_REPLICAS}]",
    )
    _require(replicas == sorted(set(replicas)), "replicas must be strictly increasing")
    loads = _decimals(data["loads"], "loads")
    _require(
        all(0 < Fraction(item) < 1 for item in loads),
        "the load of each replica must be in (0, 1)",
    )
    refresh = data["refresh_ns"]
    _require(
        type(refresh) is list
        and refresh
        and all(type(item) is int and 1 <= item <= MAX_REFRESH_NS for item in refresh),
        f"refresh_ns must be a nonempty list of integers in [1, {MAX_REFRESH_NS}]",
    )
    _require(refresh == sorted(set(refresh)), "refresh_ns must be strictly increasing")
    percentiles = percentile_fields(data["percentiles"])
    return DispatchConfig(
        name=data["name"],
        statement=data["statement"],
        source_path=path,
        source_sha256=digest,
        side=side,
        metric=metric,
        seed=_integer(data["seed"], "seed", 0, 2**63 - 1),
        slot_ns=_integer(data["slot_ns"], "slot_ns", 1, 10**9),
        requests=_integer(data["requests"], "requests", 2, MAX_REQUESTS),
        replicas=tuple(replicas),
        loads=loads,
        refresh_ns=tuple(refresh),
        percentiles=percentiles,
        config_sha256=canonical_sha256(data),
    )


def load_config(path: Path) -> DispatchConfig:
    """Read and check a config file."""

    try:
        return parse_config(
            loads_strict(
                read_bounded(path, limit=CONFIG_LIMIT, label="config"), label="config"
            )
        )
    except KernelLaunchError as error:
        raise DispatchError(str(error)) from error
