"""The time that a fleet takes to recover after the pulse.

The pulse ends at ``E = a[e]``. The fleet has recovered at the time of the
first request after the pulse from which ``L`` requests in a row succeed
on their first try. The recovery time is that time minus ``E``. If no run
of ``L`` such requests starts after the pulse, the fleet does not recover
in the run, and the recovery time is ``null``.

A fleet in a metastable state stays overloaded after its trigger is gone:
the load of the arrivals alone is below 1 again, but the retries keep the
queues long, so the first tries keep timing out.

Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence

from .dispatch_draws import DispatchError
from .retry_pulse import Requests
from .retry_replicas import Attempt

RECOVERY_RULE = (
    "recovery_ns = t[i] - E for the first request i after the pulse such "
    "that the L requests i, i + 1, ..., i + L - 1 all succeed on their first "
    "try, with E = a[e] the end of the pulse; null if no such i exists"
)


def recovery_ns(
    grouped: Sequence[Sequence[Attempt]], requests: Requests, run_length: int
) -> int | None:
    """The recovery time after the pulse, or ``None``."""

    if type(run_length) is not int or run_length < 1:
        raise DispatchError("the recovery run must be an integer >= 1")
    streak = 0
    for index in range(len(requests.times)):
        if requests.phase(index) != "after":
            continue
        if grouped[index][0].timed_out:
            streak = 0
            continue
        streak += 1
        if streak == run_length:
            return requests.times[index - run_length + 1] - requests.end_ns
    return None
