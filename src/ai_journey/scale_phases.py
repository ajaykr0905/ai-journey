"""The steps of a run: the requests that arrive in each step of the load.

The mean over a whole run mixes the low and the high steps. A fleet can
wait little in a low step and much in the high step. Step ``k`` holds the
requests with ``start[k] <= a[i] < start[k] + duration[k]``. For each step,
a block gives the offered load, the request count, the mean wait, the mean
sojourn time, the count of requests that waited and the nearest-rank
percentiles of the step, and the replica-time inside the span of the step.
Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence

from .dispatch_draws import DispatchError
from .scale_replicas import FleetRun
from .scale_schedule import Step, starts
from .speeds_report import _block

PHASE_RULE = (
    "step k holds the requests with start[k] <= a[i] < start[k] + "
    "duration[k]; the percentiles of a step are the nearest ranks over the "
    "requests of that step; the replica_ns of a step is the overlap of each "
    "replica span with the span of the step"
)


def span_overlap(spans: Sequence[tuple[int, int]], low: int, high: int) -> int:
    """The replica-time of the spans inside ``[low, high)``."""

    return sum(max(0, min(stop, high) - max(start, low)) for start, stop in spans)


def requests_in(arrivals: Sequence[int], low: int, high: int) -> tuple[int, ...]:
    """The index of each request with ``low <= a[i] < high``, in order."""

    return tuple(i for i, arrival in enumerate(arrivals) if low <= arrival < high)


def span_block(
    run: FleetRun,
    arrivals: Sequence[int],
    low: int,
    high: int,
    percentiles: tuple[str, ...],
    label: str,
) -> dict[str, object]:
    """The wait and the tail of the requests that arrive in ``[low, high)``."""

    requests = requests_in(arrivals, low, high)
    if not requests:
        raise DispatchError(f"the {label} has no request")
    return {
        "requests": len(requests),
        **_block(
            tuple(run.waits[i] for i in requests),
            tuple(run.sojourns[i] for i in requests),
            percentiles,
        ),
    }


def step_blocks(
    run: FleetRun,
    arrivals: Sequence[int],
    steps: Sequence[Step],
    percentiles: tuple[str, ...],
) -> list[dict[str, object]]:
    """One block for each step of the schedule."""

    blocks = []
    for index, (start, step) in enumerate(zip(starts(steps), steps)):
        high = start + step.duration_ns
        blocks.append(
            {
                "step": index,
                "offered": f"{step.offered.numerator}/{step.offered.denominator}",
                "start_ns": start,
                **span_block(run, arrivals, start, high, percentiles, f"step {index}"),
                "replica_ns": span_overlap(run.spans, start, high),
            }
        )
    return blocks
