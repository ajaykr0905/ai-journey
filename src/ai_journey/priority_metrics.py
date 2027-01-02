"""The numbers of each class in one run of the priority classes lab.

A class block gives the request count and the total service work of one
class, its mean wait and mean sojourn time, its longest wait and the
nearest-rank percentiles of its waits and sojourn times. The block of
``all`` gives the same numbers over both classes. The longest batch wait
shows the starvation of the batch class under strict priority. Nothing here
imports torch or numpy.
"""

from __future__ import annotations

from fractions import Fraction

from .latency_tails_quantiles import is_maximum, nearest_rank
from .matmul_model_traffic import decimal_text
from .priority_classes import CLASSES
from .priority_queue import PriorityRun

ALL = "all"
GROUPS = (*CLASSES, ALL)


def members(run: PriorityRun, group: str) -> tuple[int, ...]:
    """The index of each request of a class, or of every request for ``all``."""

    return tuple(range(len(run.classes))) if group == ALL else run.of_class(group)


def mean_wait(run: PriorityRun, group: str) -> Fraction:
    found = members(run, group)
    return Fraction(sum(run.waits[index] for index in found), len(found))


def class_block(
    run: PriorityRun, group: str, percentiles: tuple[str, ...]
) -> dict[str, object]:
    """The block of one class, or of both classes for ``all``."""

    found = members(run, group)
    waits = [run.waits[index] for index in found]
    sojourns = [run.sojourns[index] for index in found]
    return {
        "class": group,
        "requests": len(found),
        "work_ns": sum(run.services[index] for index in found),
        "mean_wait_ns": decimal_text(mean_wait(run, group), 1),
        "mean_sojourn_ns": decimal_text(Fraction(sum(sojourns), len(found)), 1),
        "waited": sum(1 for wait in waits if wait > 0),
        "max_wait_ns": max(waits),
        "percentiles": [
            {
                "percentile": item,
                "is_maximum": is_maximum(len(found), item),
                "wait_ns": nearest_rank(waits, item),
                "sojourn_ns": nearest_rank(sojourns, item),
            }
            for item in percentiles
        ],
    }


def class_blocks(
    run: PriorityRun, percentiles: tuple[str, ...]
) -> list[dict[str, object]]:
    return [class_block(run, group, percentiles) for group in GROUPS]
