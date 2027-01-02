"""The hedge delays and the service times of the hedge copies.

A hedged request sends a second copy to another replica when the first
copy has not finished after the hedge delay ``d``. This lab takes ``d``
from the sojourn times of the run with no hedge, on the same arrivals and
the same fleet: the delay of the percentile ``q`` is the nearest-rank
``q`` percentile of those sojourn times. The delay ``none`` sends no copy.

The copy of request ``i`` gets a service time of its own: a seeded uniform
draw from the same recorded samples, with the draw key ``hedge`` in place
of ``service``. So the two copies of a request can take different times,
as two real replicas can. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence

from .dispatch_draws import DispatchError, _index, _uniform
from .latency_tails_quantiles import nearest_rank

NO_HEDGE = "none"
DELAY_RULE = (
    "the delay of the percentile q is the nearest-rank q percentile of the "
    "sojourn times of the run with no hedge on the same arrivals and fleet; "
    "the delay none sends no copy"
)
COPY_RULE = (
    "the copy of request i gets the sample u mod m of the m service samples "
    "in pass order, with u the first 8 bytes of SHA-256(f'{seed}:hedge:{i}:{t}') "
    "as a big-endian integer, for t = 0, 1, ...; the first u below 2**64 - "
    "2**64 mod m counts"
)


def hedge_delay(sojourns: Sequence[int], percentile: str) -> int:
    """The nearest-rank percentile of the unhedged sojourn times, in ns."""

    if not sojourns:
        raise DispatchError("a hedge delay needs the sojourn times of a run")
    return nearest_rank(sojourns, percentile)


def copy_index(seed: int, request: int, count: int) -> int:
    """The sample index of the hedge copy of one request."""

    _index(seed, "the seed")
    _index(request, "the request index")
    return _uniform(f"{seed}:hedge:{request}", count, "sample")


def copy_times(seed: int, requests: int, samples: Sequence[int]) -> tuple[int, ...]:
    """The service time of the hedge copy of each request."""

    if not samples:
        raise DispatchError("the copies need at least one service sample")
    return tuple(
        samples[copy_index(seed, request, len(samples))] for request in range(requests)
    )
