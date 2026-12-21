"""A first-in, first-out queue with one server, for open-loop arrivals.

Request ``i`` arrives at ``a[i]`` and needs ``s[i]`` nanoseconds of service.
The server takes one request at a time, in arrival order. This is the
Lindley recursion:

- ``start[i] = max(a[i], finish[i - 1])``,
- ``wait[i] = start[i] - a[i]``,
- ``finish[i] = start[i] + s[i]``.

The sojourn time ``wait[i] + s[i]`` is the latency that a client of an
open-loop test sees. A closed-loop test at concurrency 1 sends request
``i`` only after request ``i - 1`` returns, so its wait is always zero and
it sees ``s[i]`` only. The queue wait is the part that the closed loop
hides. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .arrivals_draws import ArrivalsError

QUEUE_RULE = (
    "one server, first in first out: start[i] = max(a[i], finish[i - 1]), "
    "wait[i] = start[i] - a[i], finish[i] = start[i] + s[i], "
    "sojourn[i] = wait[i] + s[i]; in_system[i] counts the earlier requests "
    "with finish > a[i]"
)


@dataclass(frozen=True)
class QueueRun:
    """The per-request times of one queue run, in nanoseconds."""

    arrivals: tuple[int, ...]
    services: tuple[int, ...]
    starts: tuple[int, ...]
    finishes: tuple[int, ...]
    waits: tuple[int, ...]
    sojourns: tuple[int, ...]
    in_system: tuple[int, ...]

    @property
    def busy_ns(self) -> int:
        return sum(self.services)

    @property
    def span_ns(self) -> int:
        """From the first arrival to the last finish."""

        return self.finishes[-1] - self.arrivals[0]


def _times(values: object, label: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ArrivalsError(f"{label} must be a sequence of integers")
    found = tuple(values)
    if not found or any(type(value) is not int or value < 0 for value in found):
        raise ArrivalsError(f"{label} must be integers >= 0, at least one")
    return found


def run_queue(arrivals: Sequence[int], services: Sequence[int]) -> QueueRun:
    """Serve each arrival in order, with one server."""

    arrivals = _times(arrivals, "arrivals")
    services = _times(services, "services")
    if len(arrivals) != len(services):
        raise ArrivalsError("each arrival needs one service time")
    if list(arrivals) != sorted(arrivals):
        raise ArrivalsError("arrivals must not decrease")
    if any(service == 0 for service in services):
        raise ArrivalsError("each service time must be at least 1 ns")
    starts, finishes, waits = [], [], []
    previous = None
    for arrival, service in zip(arrivals, services):
        start = arrival if previous is None else max(arrival, previous)
        starts.append(start)
        waits.append(start - arrival)
        previous = start + service
        finishes.append(previous)
    in_system = tuple(
        sum(1 for finish in finishes[:index] if finish > arrival)
        for index, arrival in enumerate(arrivals)
    )
    return QueueRun(
        arrivals,
        services,
        tuple(starts),
        tuple(finishes),
        tuple(waits),
        tuple(wait + service for wait, service in zip(waits, services)),
        in_system,
    )


def cycle(values: Sequence[int], count: int) -> tuple[int, ...]:
    """The first ``count`` values of ``values`` repeated in order."""

    values = _times(values, "service samples")
    if type(count) is not int or count < 1:
        raise ArrivalsError("the count must be an integer >= 1")
    return tuple(values[index % len(values)] for index in range(count))
