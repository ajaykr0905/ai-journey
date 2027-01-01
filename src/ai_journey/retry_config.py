"""The strict config of the retry storms lab.

The config names the recorded Day 87 serve-load report by its repository
path and its SHA-256, the side and metric whose samples give the service
times, the seed and slot of the arrivals and the arrival count. Then it
gives the replica count, the base loads, the pulse window and its copies,
the timeout, the most retries of a request, the backoff, the retry budget,
the length of the run of first-try successes that marks a recovery and the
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
from .retry_policies import Backoff, checked_backoff
from .retry_pulse import Pulse, checked_pulse

__all__ = ["CONFIG_LIMIT", "FIELDS", "RetryConfig", "load_config", "parse_config"]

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
    "pulse",
    "timeout_ns",
    "max_retries",
    "backoff",
    "budget_ratio",
    "recovery_run",
    "percentiles",
}
PULSE_FIELDS = {"start", "end", "copies"}
BACKOFF_FIELDS = {"base_ns", "cap_ns"}


@dataclass(frozen=True)
class RetryConfig:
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
    pulse: Pulse
    timeout_ns: int
    max_retries: int
    backoff: Backoff
    budget_ratio: str
    recovery_run: int
    percentiles: tuple[str, ...]
    config_sha256: str

    @property
    def ratio(self) -> Fraction:
        return Fraction(self.budget_ratio)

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
            "pulse": {
                "start": self.pulse.start,
                "end": self.pulse.end,
                "copies": self.pulse.copies,
            },
            "timeout_ns": self.timeout_ns,
            "max_retries": self.max_retries,
            "backoff": {
                "base_ns": self.backoff.base_ns,
                "cap_ns": self.backoff.cap_ns,
            },
            "budget_ratio": self.budget_ratio,
            "recovery_run": self.recovery_run,
            "percentiles": list(self.percentiles),
        }


def parse_config(value: object) -> RetryConfig:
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
    requests = _integer(data["requests"], "requests", 3, MAX_REQUESTS)
    loads = _decimals(data["loads"], "loads")
    _require(
        all(0 < Fraction(item) < 1 for item in loads),
        "each base load must be in (0, 1)",
    )
    window = _fields(data["pulse"], PULSE_FIELDS, "pulse")
    pulse = checked_pulse(window["start"], window["end"], window["copies"], requests)
    _require(
        all(pulse.copies * Fraction(item) > 1 for item in loads),
        "the pulse must put each base load above 1: copies * load > 1",
    )
    _require(
        requests + (pulse.end - pulse.start) * (pulse.copies - 1) <= MAX_REQUESTS,
        f"the requests with the pulse copies must be at most {MAX_REQUESTS}",
    )
    delays = _fields(data["backoff"], BACKOFF_FIELDS, "backoff")
    (ratio,) = _decimals([data["budget_ratio"]], "budget_ratio")
    _require(0 < Fraction(ratio) <= 1, "budget_ratio must be in (0, 1]")
    return RetryConfig(
        name=data["name"],
        statement=data["statement"],
        source_path=path,
        source_sha256=digest,
        side=side,
        metric=metric,
        seed=_integer(data["seed"], "seed", 0, 2**63 - 1),
        slot_ns=_integer(data["slot_ns"], "slot_ns", 1, 10**9),
        requests=requests,
        replicas=_integer(data["replicas"], "replicas", 1, MAX_REPLICAS),
        loads=loads,
        pulse=pulse,
        timeout_ns=_integer(data["timeout_ns"], "timeout_ns", 1, 10**12),
        max_retries=_integer(data["max_retries"], "max_retries", 0, 8),
        backoff=checked_backoff(delays["base_ns"], delays["cap_ns"]),
        budget_ratio=ratio,
        recovery_run=_integer(data["recovery_run"], "recovery_run", 1, requests),
        percentiles=percentile_fields(data["percentiles"]),
        config_sha256=canonical_sha256(data),
    )


def load_config(path: Path) -> RetryConfig:
    """Read and check a config file."""

    try:
        return parse_config(
            loads_strict(
                read_bounded(path, limit=CONFIG_LIMIT, label="config"), label="config"
            )
        )
    except KernelLaunchError as error:
        raise DispatchError(str(error)) from error
