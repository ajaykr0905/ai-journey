"""The load of a fleet of unequal speed and a split-queue model, in fractions.

Replica ``r`` serves a request in ``s * f[r]`` ns, so it does ``1 / f[r]``
of the work of a replica with the factor 1. The capacity of the fleet is
``C = sum(1 / f[r])``. With one arrival per slot at probability ``p`` and
slots of ``slot_ns``, the arrival rate is ``lambda = p / slot_ns`` per ns,
and the load of the fleet is ``rho = lambda * E[S] / C``.

A split sends each request to replica ``r`` at the share ``q[r]``:

- the ``equal`` split has ``q[r] = 1 / n``, as the random policy,
- the ``weighted`` split has ``q[r] = (1 / f[r]) / C``, as the weighted
  random policy, so each replica has the load ``rho`` of the fleet.

A random split of Poisson arrivals gives each replica Poisson arrivals at
the rate ``lambda[r] = q[r] * lambda``. Each replica is then an M/G/1 queue
at the load ``rho[r] = lambda[r] * f[r] * E[S]``, and the
Pollaczek-Khinchine formula gives its mean wait ``W[r] = lambda[r] *
f[r]**2 * E[S**2] / (2 * (1 - rho[r]))``. The mean wait of a request is
``sum(q[r] * W[r])``. A replica with ``rho[r] >= 1`` has no steady state,
so its wait and the mean wait are ``None``.

The slot arrivals are the discrete form of Poisson arrivals, and the
round-robin policies are not random splits, so the model is a check of the
order of size. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from .dispatch_draws import DispatchError
from .dispatch_load import _moments
from .speeds_fleet import capacity, checked_fleet

SPLITS = ("equal", "weighted")
MODEL_RULE = (
    "C = sum(1 / f[r]); lambda = p / slot_ns; rho = lambda * mean(S) / C; p "
    "for a target rho is rho * C * slot_ns / mean(S); the equal split has "
    "q[r] = 1 / n and the weighted split has q[r] = (1 / f[r]) / C; lambda[r] "
    "= q[r] * lambda; rho[r] = lambda[r] * f[r] * mean(S); W[r] = lambda[r] "
    "* f[r]**2 * mean(S**2) / (2 * (1 - rho[r])), or none if rho[r] >= 1; "
    "the mean wait is sum(q[r] * W[r]), or none if a W[r] is none"
)


def _slot(slot_ns: int) -> int:
    if type(slot_ns) is not int or slot_ns < 1:
        raise DispatchError("slot_ns must be an integer >= 1")
    return slot_ns


def probability_for_load(
    rho: Fraction, fleet: Sequence[int], slot_ns: int, services: Sequence[int]
) -> Fraction:
    """The slot probability that gives the fleet the load ``rho``."""

    if type(rho) is not Fraction or not 0 < rho < 1:
        raise DispatchError("the load of the fleet must be a Fraction in (0, 1)")
    fleet = checked_fleet(fleet)
    slot_ns = _slot(slot_ns)
    average, _ = _moments(services)
    p = rho * capacity(fleet) * slot_ns / average
    if not 0 < p < 1:
        raise DispatchError(
            f"the load {rho} on the fleet {list(fleet)} needs a slot probability "
            f"of {p}; use a shorter slot"
        )
    return p


def _shares(fleet: tuple[int, ...], split: str) -> tuple[Fraction, ...]:
    if split == "equal":
        return tuple(Fraction(1, len(fleet)) for _ in fleet)
    if split == "weighted":
        total = capacity(fleet)
        return tuple(Fraction(1, factor) / total for factor in fleet)
    raise DispatchError(f"the split must be one of {SPLITS}")


def split_rates(
    p: Fraction, slot_ns: int, fleet: Sequence[int], split: str
) -> tuple[Fraction, ...]:
    """The arrival rate of each replica, per ns."""

    fleet = checked_fleet(fleet)
    rate = p / _slot(slot_ns)
    return tuple(share * rate for share in _shares(fleet, split))


def replica_loads(
    p: Fraction, slot_ns: int, services: Sequence[int], fleet: Sequence[int], split: str
) -> tuple[Fraction, ...]:
    """``rho[r] = lambda[r] * f[r] * E[S]`` for each replica."""

    fleet = checked_fleet(fleet)
    average, _ = _moments(services)
    rates = split_rates(p, slot_ns, fleet, split)
    return tuple(rate * factor * average for rate, factor in zip(rates, fleet))


def split_waits(
    p: Fraction, slot_ns: int, services: Sequence[int], fleet: Sequence[int], split: str
) -> tuple[Fraction | None, ...]:
    """The M/G/1 mean wait of each replica, or ``None`` if ``rho[r] >= 1``."""

    fleet = checked_fleet(fleet)
    _, second = _moments(services)
    rates = split_rates(p, slot_ns, fleet, split)
    loads = replica_loads(p, slot_ns, services, fleet, split)
    return tuple(
        None if load >= 1 else rate * factor**2 * second / (2 * (1 - load))
        for rate, factor, load in zip(rates, fleet, loads)
    )


def split_mean_wait(
    p: Fraction, slot_ns: int, services: Sequence[int], fleet: Sequence[int], split: str
) -> Fraction | None:
    """The mean wait of a request, or ``None`` if a replica is overloaded."""

    fleet = checked_fleet(fleet)
    waits = split_waits(p, slot_ns, services, fleet, split)
    if any(wait is None for wait in waits):
        return None
    return sum(
        (share * wait for share, wait in zip(_shares(fleet, split), waits)),
        Fraction(0),
    )
