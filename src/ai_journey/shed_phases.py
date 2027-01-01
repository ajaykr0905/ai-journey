"""The two halves of a run: the early requests and the late requests.

A mean over a whole run hides a queue that grows. With no admission
limit above a load of 1, the late requests wait much longer than the early
requests, and a longer run gives a larger wait. The ``early`` phase holds
the first ``N // 2`` requests by arrival and the ``late`` phase holds the
others. For the admitted requests of each phase, a block gives the mean
wait, the mean sojourn time and the nearest-rank percentiles of the sojourn
time. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from fractions import Fraction

from .dispatch_draws import DispatchError
from .latency_tails_quantiles import nearest_rank
from .matmul_model_traffic import decimal_text
from .shed_replicas import ShedRun

PHASES = ("early", "late")
PHASE_RULE = (
    "the early phase holds the requests i < N // 2 and the late phase holds "
    "the requests i >= N // 2; the means and the nearest-rank percentiles of a "
    "phase are over its admitted requests"
)


def phase_requests(run: ShedRun, phase: str) -> range:
    """The index of each request of the phase, in order."""

    if phase not in PHASES:
        raise DispatchError(f"the phase must be one of {PHASES}")
    half = len(run.arrivals) // 2
    return range(half) if phase == "early" else range(half, len(run.arrivals))


def admitted_block(
    run: ShedRun, requests: range, percentiles: tuple[str, ...]
) -> dict[str, object]:
    """The counts, means and sojourn percentiles of some requests of a run."""

    kept = [index for index in requests if run.admitted[index]]
    if not kept:
        raise DispatchError("a block needs at least one admitted request")
    waits = [run.starts[index] - run.arrivals[index] for index in kept]
    sojourns = [run.finishes[index] - run.arrivals[index] for index in kept]
    return {
        "requests": len(requests),
        "admitted": len(kept),
        "rejected": len(requests) - len(kept),
        "mean_wait_ns": decimal_text(Fraction(sum(waits), len(kept)), 1),
        "mean_sojourn_ns": decimal_text(Fraction(sum(sojourns), len(kept)), 1),
        "percentiles": [
            {"percentile": item, "sojourn_ns": nearest_rank(sojourns, item)}
            for item in percentiles
        ],
        "max_sojourn_ns": max(sojourns),
    }


def phase_block(
    run: ShedRun, phase: str, percentiles: tuple[str, ...]
) -> dict[str, object]:
    return {
        "phase": phase,
        **admitted_block(run, phase_requests(run, phase), percentiles),
    }
