"""The two phases of a run: the requests before and after the change.

The mean over a whole run mixes the two phases. A policy can wait little
before the change and much after it, or the reverse. The ``before`` phase
holds the requests with ``a[i] < T``, and the ``after`` phase holds the
others. For each phase, a block gives the request count, the mean wait, the
mean sojourn time, the count of requests that waited, the nearest-rank
percentiles of the phase and the request count and total work of each
replica in the phase. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from .dispatch_draws import DispatchError
from .drift_replicas import DriftRun
from .speeds_report import _block

PHASES = ("before", "after")
PHASE_RULE = (
    "the before phase holds the requests with a[i] < T and the after phase holds "
    "the requests with a[i] >= T; the percentiles of a phase are the nearest "
    "ranks over the requests of that phase"
)


def phase_requests(run: DriftRun, phase: str) -> tuple[int, ...]:
    """The index of each request of the phase, in order."""

    if phase not in PHASES:
        raise DispatchError(f"the phase must be one of {PHASES}")
    after = phase == "after"
    return tuple(
        index
        for index, arrival in enumerate(run.arrivals)
        if (arrival >= run.change_ns) == after
    )


def phase_block(
    run: DriftRun, phase: str, percentiles: tuple[str, ...]
) -> dict[str, object]:
    """The wait, the tail and the balance of the requests of one phase."""

    requests = phase_requests(run, phase)
    if not requests:
        raise DispatchError(f"the {phase} phase has no request")
    busy = [0] * run.scenario.replicas
    counts = [0] * run.scenario.replicas
    for index in requests:
        counts[run.assigned[index]] += 1
        busy[run.assigned[index]] += run.work[index]
    return {
        "phase": phase,
        "requests": len(requests),
        **_block(
            tuple(run.waits[index] for index in requests),
            tuple(run.sojourns[index] for index in requests),
            percentiles,
        ),
        "requests_per_replica": counts,
        "busy_ns": busy,
    }
