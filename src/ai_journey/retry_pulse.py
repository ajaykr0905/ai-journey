"""Open-loop requests with a short overload pulse.

The arrivals come from the seeded Bernoulli slots of the open-loop arrivals
lab, at a base load below 1. A pulse is a window of arrivals ``[b, e)``. In
the window, each arrival brings ``m`` requests at the same time, so the
offered load in the window is ``m`` times the base load. The pulse starts
at ``a[b]`` and ends at ``a[e]``, the first arrival after the window.

Each request keeps the index of its arrival, so the phase of a request is
``before`` for an arrival below ``b``, ``pulse`` for an arrival in ``[b,
e)`` and ``after`` for the rest. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .dispatch_draws import DispatchError

PHASES = ("before", "pulse", "after")
PULSE_RULE = (
    "arrival k in the pulse window [b, e) brings m requests at a[k], and "
    "each other arrival brings one request; the pulse starts at a[b] and "
    "ends at a[e]; a request of arrival k is in the phase before if k < b, "
    "pulse if b <= k < e and after if k >= e"
)


@dataclass(frozen=True)
class Pulse:
    """The window ``[start, end)`` of arrivals and the copies ``m``."""

    start: int
    end: int
    copies: int


@dataclass(frozen=True)
class Requests:
    """The send time and the arrival index of each request, in order."""

    times: tuple[int, ...]
    arrivals: tuple[int, ...]
    start_ns: int
    end_ns: int
    pulse: Pulse

    def phase(self, request: int) -> str:
        arrival = self.arrivals[request]
        if arrival < self.pulse.start:
            return "before"
        return "pulse" if arrival < self.pulse.end else "after"


def checked_pulse(start: object, end: object, copies: object, count: int) -> Pulse:
    """A pulse window inside ``count`` arrivals with arrivals on both sides."""

    if type(start) is not int or type(end) is not int:
        raise DispatchError("the pulse window must have integer bounds")
    if not 1 <= start < end < count:
        raise DispatchError("the pulse window must satisfy 1 <= start < end < count")
    if type(copies) is not int or not 2 <= copies <= 8:
        raise DispatchError("the pulse copies must be an integer in [2, 8]")
    return Pulse(start, end, copies)


def pulse_requests(arrivals: Sequence[int], pulse: Pulse) -> Requests:
    """The requests of the arrivals, with ``m`` copies in the window."""

    pulse = checked_pulse(pulse.start, pulse.end, pulse.copies, len(arrivals))
    times, owners = [], []
    for index, time in enumerate(arrivals):
        copies = pulse.copies if pulse.start <= index < pulse.end else 1
        times.extend([time] * copies)
        owners.extend([index] * copies)
    return Requests(
        tuple(times),
        tuple(owners),
        arrivals[pulse.start],
        arrivals[pulse.end],
        pulse,
    )
