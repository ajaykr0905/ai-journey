"""The check of the conservation law in the priority classes lab.

Kleinrock's conservation law says that for a queue that does not preempt
and never idles while a request waits, the sum over the classes of
``rho_c * W_c`` does not depend on the order of service, when the service
time does not depend on the class. ``rho_c`` is the load of class ``c`` and
``W_c`` its mean wait. A priority policy can only move wait from one class
to the other.

For one run, the lab estimates ``rho_c`` with ``work_c``, the total service
time of class ``c``, so the load-weighted mean wait is
``sum_c work_c * W_c / sum_c work_c``. All the policies of one row send the
same requests, so the check compares their load-weighted mean waits with
the one of ``fifo``. The law holds within simulation noise when the largest
gap, as a fraction of the FIFO value, is at most the tolerance of the
config. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from .dispatch_draws import DispatchError
from .matmul_model_traffic import decimal_text
from .priority_classes import CLASSES
from .priority_metrics import mean_wait, members
from .priority_queue import FIFO, PriorityRun, label

CONSERVATION_RULE = (
    "the load-weighted mean wait of a run is sum_c work_c * W_c / sum_c "
    "work_c over the two classes, with work_c the total service time and W_c "
    "the mean wait of class c; the law holds when the largest gap between "
    "two policies of a row, divided by the fifo value, is at most the "
    "tolerance"
)


def weighted_mean_wait(run: PriorityRun) -> Fraction:
    """The load-weighted mean wait of one run, in ns."""

    total = Fraction(0)
    work = 0
    for name in CLASSES:
        share = sum(run.services[index] for index in members(run, name))
        total += share * mean_wait(run, name)
        work += share
    return total / work


def conservation_block(
    runs: Sequence[PriorityRun], tolerance: Fraction
) -> dict[str, object]:
    """The load-weighted mean wait of each policy and the check of the law."""

    if not runs or runs[0].policy != FIFO:
        raise DispatchError("the first run of a conservation check must be fifo")
    first = runs[0]
    if any(
        (run.arrivals, run.services, run.classes)
        != (first.arrivals, first.services, first.classes)
        for run in runs
    ):
        raise DispatchError("each run of a conservation check must send one input")
    values = [weighted_mean_wait(run) for run in runs]
    spread = (max(values) - min(values)) / values[0]
    return {
        "weighted_mean_wait_ns": [
            {"policy": label(run.policy, run.weight), "value": decimal_text(value, 1)}
            for run, value in zip(runs, values)
        ],
        "relative_spread": decimal_text(spread, 4),
        "tolerance": decimal_text(tolerance, 4),
        "holds": spread <= tolerance,
    }
