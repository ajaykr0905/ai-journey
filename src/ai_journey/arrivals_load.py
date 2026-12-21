"""Offered load and the Pollaczek-Khinchine mean wait, in exact fractions.

With one arrival per slot at probability ``p`` and slots of ``slot_ns``,
the arrival rate is ``lambda = p / slot_ns`` per nanosecond. With service
times ``S``, the offered load is ``rho = lambda * E[S]``. A queue with one
server keeps up only when ``rho < 1``.

For Poisson arrivals and independent service times, the M/G/1 formula of
Pollaczek and Khinchine gives the mean wait in the queue:
``E[W] = lambda * E[S**2] / (2 * (1 - rho))``. The slot arrivals here are
the discrete form of Poisson arrivals, so the formula is a check of the
order of size, not an exact match. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from .arrivals_draws import ArrivalsError, probability

LOAD_RULE = (
    "lambda = p / slot_ns; rho = lambda * mean(S); p for a target rho is "
    "rho * slot_ns / mean(S); M/G/1 Pollaczek-Khinchine mean wait "
    "E[W] = lambda * mean(S**2) / (2 * (1 - rho)) for rho < 1"
)


def _services(values: Sequence[int]) -> tuple[int, ...]:
    found = tuple(values)
    if not found or any(type(value) is not int or value < 1 for value in found):
        raise ArrivalsError("service samples must be integers >= 1, at least one")
    return found


def mean(values: Sequence[int]) -> Fraction:
    found = _services(values)
    return Fraction(sum(found), len(found))


def second_moment(values: Sequence[int]) -> Fraction:
    found = _services(values)
    return Fraction(sum(value * value for value in found), len(found))


def probability_for_load(
    rho: Fraction, slot_ns: int, services: Sequence[int]
) -> Fraction:
    """The slot probability that gives the offered load ``rho``."""

    if type(rho) is not Fraction or rho <= 0:
        raise ArrivalsError("the offered load must be a Fraction > 0")
    if type(slot_ns) is not int or slot_ns < 1:
        raise ArrivalsError("slot_ns must be an integer >= 1")
    p = rho * slot_ns / mean(services)
    if not 0 < p < 1:
        raise ArrivalsError(
            f"offered load {rho} needs a slot probability of {p}; use a shorter slot"
        )
    return probability(p)


def offered_load(p: Fraction, slot_ns: int, services: Sequence[int]) -> Fraction:
    """``rho = (p / slot_ns) * mean(S)``."""

    return probability(p) / slot_ns * mean(services)


def pk_mean_wait(p: Fraction, slot_ns: int, services: Sequence[int]) -> Fraction | None:
    """The M/G/1 mean wait, or None when ``rho >= 1`` and no steady state exists."""

    rho = offered_load(p, slot_ns, services)
    if rho >= 1:
        return None
    rate = p / slot_ns
    return rate * second_moment(services) / (2 * (1 - rho))
