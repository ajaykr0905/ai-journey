"""Fleets whose slowdown factors change once during the run.

The replica speeds lab gives each replica one slowdown factor for the whole
run. A real replica can change its speed during a run: a host can get a busy
neighbour, a GPU can throttle, or a slow host can come back to full speed.
A scenario of this lab has two fleets of the same size, the factors
``before[r]`` and ``after[r]``, and one change time ``T``:

- a request that starts its service at replica ``r`` before ``T`` takes
  ``s[i] * before[r]`` ns,
- a request that starts at ``T`` or later takes ``s[i] * after[r]`` ns, so
  a request in service at ``T`` keeps its work time.

The change time is the arrival time ``a[k]`` of the change request ``k``, so
the first ``k`` requests arrive before the change for each load. The load of
a scenario uses the fleet with the smaller capacity, or the fleet before the
change on a tie, so that no phase of the run has a load above the target.
Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .dispatch_config import NAME
from .dispatch_draws import DispatchError
from .speeds_fleet import capacity, checked_fleet

SCENARIO_RULE = (
    "a scenario has the fleets before and after of the same size and the change "
    "time T = a[k] of the change request k; a request i that starts at replica r "
    "with start[i] < T takes work[i] = s[i] * before[r], and with start[i] >= T "
    "it takes work[i] = s[i] * after[r]; the load uses the fleet with the "
    "smaller capacity, or the fleet before on a tie"
)


@dataclass(frozen=True)
class Scenario:
    """A named fleet whose factors change from ``before`` to ``after``."""

    name: str
    before: tuple[int, ...]
    after: tuple[int, ...]

    @property
    def replicas(self) -> int:
        return len(self.before)

    @property
    def changed(self) -> tuple[int, ...]:
        """The index of each replica whose factor changes."""

        return tuple(
            replica
            for replica, (old, new) in enumerate(zip(self.before, self.after))
            if old != new
        )

    def factors(self, time: int, change_ns: int) -> tuple[int, ...]:
        """The factors of a request that starts its service at ``time``."""

        return self.before if time < change_ns else self.after

    @property
    def load_fleet(self) -> tuple[int, ...]:
        """The fleet whose capacity gives the load of the scenario."""

        if capacity(self.after) < capacity(self.before):
            return self.after
        return self.before

    @property
    def capacity(self) -> Fraction:
        return capacity(self.load_fleet)


def checked_scenario(name: object, before: object, after: object) -> Scenario:
    """A scenario, after a check of its name and of its two fleets."""

    if type(name) is not str or NAME.match(name) is None:
        raise DispatchError("a scenario name must be a lowercase slug")
    old, new = checked_fleet(before), checked_fleet(after)
    if len(old) != len(new):
        raise DispatchError("the two fleets of a scenario must have the same size")
    if old == new:
        raise DispatchError("the fleet after the change must differ from before")
    return Scenario(name, old, new)


def change_time(arrivals: Sequence[int], change_request: object) -> int:
    """The arrival time of the change request, which must have one before it."""

    if type(change_request) is not int or not 1 <= change_request < len(arrivals):
        raise DispatchError(
            "the change request must be an integer index in [1, requests)"
        )
    return arrivals[change_request]
