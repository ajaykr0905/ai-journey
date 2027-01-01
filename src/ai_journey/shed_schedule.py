"""Open-loop arrivals at offered loads below and above the fleet capacity.

The labs before this one keep the load of the fleet below 1, so each queue
has a steady state. A real service also gets more requests than it can
serve: a retry storm, a batch job or a launch can push the offered load
above 1. This lab sends open-loop arrivals to a fleet of ``n`` equal
replicas at an offered load ``rho`` from below 1 to above 1.

The arrivals use the seeded slots of the arrivals lab. A slot of
``slot_ns`` ns holds one arrival with the probability ``p``, so the arrival
rate is ``p / slot_ns``. The offered load of the fleet is ``rho = (p /
slot_ns) * mean(S) / n``, so ``p = rho * n * slot_ns / mean(S)``. The
arrivals are open-loop: they do not wait for a response, and they do not
slow down when the fleet is full. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from .arrivals_draws import arrival_times
from .arrivals_load import mean
from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_replicas

MAX_LOAD = Fraction(2)
LOAD_RULE = (
    "the offered load of n equal replicas is rho = (p / slot_ns) * mean(S) / n, "
    "so the slot probability for a target rho is p = rho * n * slot_ns / "
    "mean(S); the arrivals are open-loop and do not slow down when the fleet "
    "is full"
)


def probability_for_load(
    rho: Fraction, replicas: int, slot_ns: int, samples: Sequence[int]
) -> Fraction:
    """The slot probability that gives ``replicas`` equal replicas the load."""

    if type(rho) is not Fraction or not 0 < rho <= MAX_LOAD:
        raise DispatchError(f"the offered load must be a Fraction in (0, {MAX_LOAD}]")
    replicas = checked_replicas(replicas)
    if type(slot_ns) is not int or slot_ns < 1:
        raise DispatchError("slot_ns must be an integer >= 1")
    if not samples or any(type(item) is not int or item < 1 for item in samples):
        raise DispatchError("the samples must be integers >= 1, at least one")
    p = rho * replicas * slot_ns / mean(samples)
    if not 0 < p < 1:
        raise DispatchError(
            f"the load {rho} on {replicas} replicas needs a slot probability of "
            f"{p}; use a shorter slot"
        )
    return p


def offered_arrivals(
    seed: int,
    count: int,
    slot_ns: int,
    rho: Fraction,
    replicas: int,
    samples: Sequence[int],
) -> tuple[Fraction, tuple[int, ...]]:
    """The slot probability and the arrival times for the offered load."""

    p = probability_for_load(rho, replicas, slot_ns, samples)
    return p, arrival_times(seed, count, slot_ns, p)
