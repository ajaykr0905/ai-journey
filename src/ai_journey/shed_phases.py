"""The two halves of a run: the early requests and the late requests.

A mean over a whole run hides a queue that grows. With no admission
limit above a load of 1, the late requests wait much longer than the early
requests, and a longer run gives a larger wait. The ``early`` phase holds
the first ``N // 2`` requests by arrival and the ``late`` phase holds the
others. For the admitted requests of each phase, a block gives the mean
wait, the mean sojourn time and the nearest-rank percentiles of the sojourn
time.

For the whole run, the block also gives the reject rate, the count of
admitted requests that finish within the SLO and the goodput: that count
per second over the span from the first arrival to the end of the run,
the last arrival or the last finish. A rejected request and a request that
misses the SLO add nothing to the goodput. Nothing here imports torch or numpy.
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

GOODPUT_RULE = (
    "reject_rate = rejected / N; good counts the admitted requests with "
    "sojourn[i] <= D; span = max(a[N-1], max(finish)) - a[0]; goodput_per_s = "
    "good * 10**9 / span"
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


def run_block(
    run: ShedRun, slo_ns: int, percentiles: tuple[str, ...]
) -> dict[str, object]:
    """The block of a whole run, with its reject rate and its goodput."""

    if type(slo_ns) is not int or slo_ns < 1:
        raise DispatchError("the SLO must be an integer >= 1 ns")
    block = admitted_block(run, range(len(run.arrivals)), percentiles)
    good = sum(1 for sojourn in run.sojourns if sojourn <= slo_ns)
    end = max(run.arrivals[-1], *[item for item in run.finishes if item is not None])
    span = end - run.arrivals[0]
    return {
        **block,
        "reject_rate": decimal_text(Fraction(block["rejected"], block["requests"]), 4),
        "within_slo": good,
        "span_ns": span,
        "goodput_per_s": decimal_text(Fraction(good * 10**9, span), 1),
    }
