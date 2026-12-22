"""The service times of the replica dispatch lab, from a verified report.

The config pins the recorded Day 87 serve-load report by its SHA-256. The
arrivals lab checks that hash and rebuilds the samples of the declared side
and metric, after the Day 87 verifier passes. This module reads the same
samples.

The arrivals lab gives request ``i`` the sample ``i mod m``. A round-robin
policy over 2, 4 or 8 replicas would then send the same few samples of the
24 to each replica every time, so the replicas would not see one service
time distribution. Thus each request here gets a seeded uniform draw of
the samples, independent of the replica draws.
"""

from __future__ import annotations

from .arrivals_draws import ArrivalsError
from .arrivals_services import SOURCE_LIMIT
from .arrivals_services import service_samples as recorded_samples
from .dispatch_config import DispatchConfig
from .dispatch_draws import DispatchError, sample_index

__all__ = ["SOURCE_LIMIT", "service_samples", "service_times"]


def service_samples(config: DispatchConfig, payload: bytes) -> tuple[int, ...]:
    """The samples of the declared side and metric, in pass order."""

    try:
        return recorded_samples(config, payload)
    except ArrivalsError as error:
        raise DispatchError(str(error)) from error


def service_times(config: DispatchConfig, payload: bytes) -> tuple[int, ...]:
    """The service time of each request, from its seeded sample draw."""

    samples = service_samples(config, payload)
    return tuple(
        samples[sample_index(config.seed, request, len(samples))]
        for request in range(config.requests)
    )
