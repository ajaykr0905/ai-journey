"""The hedge rate and the extra work of a hedged run.

A hedge cuts a long sojourn time only if the copy finishes first, and each
copy adds work to the fleet. For each run, the block gives:

- ``hedged``, the count of requests that sent a copy, and the
  ``hedge_rate``, that count over the request count,
- ``copy_wins``, the count of requests whose copy gave the response,
- the busy time ``busy_ns`` of each replica and its sum,
- ``wasted_ns``, the work of the copies that did not give the response,
- ``extra_work``, the busy time of the fleet over the busy time of the run
  with no hedge on the same arrivals, minus 1.

With ``cancel``, a copy that loses does only the work up to the response.
With ``no-cancel``, it does all of its work. Nothing here imports torch or
numpy.
"""

from __future__ import annotations

from fractions import Fraction

from .dispatch_draws import DispatchError
from .hedge_replicas import HedgeRun
from .matmul_model_traffic import decimal_text

WORK_RULE = (
    "hedge_rate = hedged / requests; busy_ns[r] is the work that replica r "
    "did, with the part of each stopped copy up to its stop; wasted_ns is the "
    "work of the copies that did not give the response; extra_work = "
    "sum(busy_ns) / sum(busy_ns of the run with no hedge) - 1"
)


def extra_work(run: HedgeRun, baseline_busy_ns: int) -> Fraction:
    """The busy time of the run over the baseline busy time, minus 1."""

    if type(baseline_busy_ns) is not int or baseline_busy_ns < 1:
        raise DispatchError("the baseline busy time must be an integer >= 1")
    return Fraction(sum(run.busy_ns), baseline_busy_ns) - 1


def work_block(run: HedgeRun, baseline_busy_ns: int) -> dict[str, object]:
    """The hedge rate, the busy time and the extra work of one run."""

    return {
        "hedged": run.hedged,
        "hedge_rate": decimal_text(Fraction(run.hedged, len(run.arrivals)), 3),
        "copy_wins": run.copy_wins,
        "busy_ns": list(run.busy_ns),
        "busy_total_ns": sum(run.busy_ns),
        "wasted_ns": run.wasted_ns,
        "extra_work": decimal_text(extra_work(run, baseline_busy_ns), 4),
    }
