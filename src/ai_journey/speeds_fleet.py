"""Replica fleets of unequal speed for the replica speeds lab.

The replica dispatch lab gives each replica the same service time
distribution. Real replicas are not always equal: one host can have an
older CPU, a slower GPU or a busy neighbour. This lab gives replica ``j``
an integer slowdown factor ``f[j]``. The replica takes ``s * f[j]`` ns to
serve a request with the base service time ``s``, so a replica with
``f = 2`` is twice as slow.

The speed of replica ``j`` is ``1 / f[j]``. The capacity of the fleet is
the sum of the speeds, in units of one replica with ``f = 1``. The weight
of replica ``j`` is ``lcm(f) / f[j]``, so the weights are the smallest
integers in the ratio of the speeds. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import lcm

from .dispatch_draws import DispatchError
from .dispatch_replicas import MAX_REPLICAS

MAX_FACTOR = 16
FLEET_RULE = (
    "replica j serves a request with the base service time s in s * f[j] ns, "
    "with f[j] an integer slowdown factor; speed[j] = 1 / f[j]; capacity = "
    "sum(speed[j]) in units of one replica with f = 1; weight[j] = lcm(f) / f[j]"
)


def checked_fleet(value: object) -> tuple[int, ...]:
    """The slowdown factors of a fleet, after a check of each one."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise DispatchError("a fleet must be a list of slowdown factors")
    fleet = tuple(value)
    if not 1 <= len(fleet) <= MAX_REPLICAS:
        raise DispatchError(f"a fleet must have 1 to {MAX_REPLICAS} replicas")
    if any(
        type(factor) is not int or not 1 <= factor <= MAX_FACTOR for factor in fleet
    ):
        raise DispatchError(
            f"each slowdown factor must be an integer in [1, {MAX_FACTOR}]"
        )
    return fleet


def capacity(fleet: Sequence[int]) -> Fraction:
    """The sum of the speeds ``1 / f[j]``."""

    return sum((Fraction(1, factor) for factor in checked_fleet(fleet)), Fraction(0))


def weights(fleet: Sequence[int]) -> tuple[int, ...]:
    """The integer weights ``lcm(f) / f[j]``, in the ratio of the speeds."""

    fleet = checked_fleet(fleet)
    common = lcm(*fleet)
    return tuple(common // factor for factor in fleet)
