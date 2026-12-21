"""The service times of the arrivals lab, from a verified Day 87 report.

The config pins the recorded Day 87 serve-load report by its SHA-256. This
module checks that hash, then rebuilds the per-request latencies with
``latency_tails_samples.side_samples``, which runs the Day 87 verifier
first. The samples of the declared side and metric are the service times
of the queue. A tampered report gives no service times.
"""

from __future__ import annotations

from hashlib import sha256

from .arrivals_config import ArrivalsConfig
from .arrivals_draws import ArrivalsError
from .kernel_launch_io import loads_strict
from .kernel_launch_plan import KernelLaunchError
from .latency_tails_quantiles import LatencyTailsError
from .latency_tails_samples import side_samples

SOURCE_LIMIT = 4 * 1024 * 1024


def read_source(payload: bytes, config: ArrivalsConfig) -> dict:
    """The decoded source report, after a check of its file SHA-256."""

    if type(payload) is not bytes:
        raise TypeError("the source payload must be bytes")
    if sha256(payload).hexdigest() != config.source_sha256:
        raise ArrivalsError("the source file does not match the config SHA-256")
    try:
        value = loads_strict(payload, label="source report")
    except KernelLaunchError as error:
        raise ArrivalsError(str(error)) from error
    if type(value) is not dict:
        raise ArrivalsError("the source report must be a JSON object")
    return value


def service_samples(config: ArrivalsConfig, payload: bytes) -> tuple[int, ...]:
    """The samples of the declared side and metric, in pass order."""

    report = read_source(payload, config)
    try:
        sides = side_samples(report)
    except LatencyTailsError as error:
        raise ArrivalsError(str(error)) from error
    if config.side not in sides:
        raise ArrivalsError(f"the source report has no side {config.side!r}")
    return tuple(sides[config.side][config.metric])
