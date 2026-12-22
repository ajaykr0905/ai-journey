"""The load of each replica and two queueing models, in exact fractions.

With one arrival per slot at probability ``p`` and slots of ``slot_ns``,
the arrival rate is ``lambda = p / slot_ns`` per nanosecond. With service
times ``S`` and ``n`` replicas, the offered traffic is ``a = lambda *
E[S]`` erlangs, and the load of each replica is ``rho = a / n``.

Two models give a mean wait to compare with the runs:

- Split queues. A random split of Poisson arrivals gives each replica
  Poisson arrivals at the rate ``lambda / n``. Each replica is then an
  M/G/1 queue at the load ``rho``, and the Pollaczek-Khinchine formula
  gives ``E[W] = (lambda / n) * E[S**2] / (2 * (1 - rho))``.
- One central queue. For exponential service times, Erlang C gives the
  wait probability ``C(n, a)`` of M/M/n and the mean wait ``C(n, a) *
  E[S] / (n - a)``. For other service times, the Allen-Cunneen
  approximation multiplies that wait by ``(1 + cs**2) / 2``, with ``cs``
  the coefficient of variation of ``S``. This is an approximation, not an
  exact M/G/n result. With one server, it is the Pollaczek-Khinchine wait.

The slot arrivals are the discrete form of Poisson arrivals, so both models
are a check of the order of size. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from .arrivals_draws import ArrivalsError
from .arrivals_load import mean, second_moment
from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_replicas

MODEL_RULE = (
    "lambda = p / slot_ns; a = lambda * mean(S) erlangs; rho = a / n; p for "
    "a target rho is rho * n * slot_ns / mean(S); split queues: E[W] = "
    "(lambda / n) * mean(S**2) / (2 * (1 - rho)); central queue: Erlang C "
    "C(n, a) from the Erlang B recursion B(k) = a * B(k - 1) / (k + a * "
    "B(k - 1)), C = n * B / (n - a * (1 - B)), and the Allen-Cunneen "
    "approximation E[W] = C(n, a) * mean(S**2) / (2 * mean(S) * (n - a))"
)


def _moments(services: Sequence[int]) -> tuple[Fraction, Fraction]:
    try:
        return mean(services), second_moment(services)
    except ArrivalsError as error:
        raise DispatchError(str(error)) from error


def probability_for_load(
    rho: Fraction, replicas: int, slot_ns: int, services: Sequence[int]
) -> Fraction:
    """The slot probability that gives each of ``replicas`` the load ``rho``."""

    if type(rho) is not Fraction or not 0 < rho < 1:
        raise DispatchError("the load of each replica must be a Fraction in (0, 1)")
    replicas = checked_replicas(replicas)
    if type(slot_ns) is not int or slot_ns < 1:
        raise DispatchError("slot_ns must be an integer >= 1")
    average, _ = _moments(services)
    p = rho * replicas * slot_ns / average
    if not 0 < p < 1:
        raise DispatchError(
            f"the load {rho} on {replicas} replicas needs a slot probability of "
            f"{p}; use a shorter slot"
        )
    return p


def offered_erlangs(p: Fraction, slot_ns: int, services: Sequence[int]) -> Fraction:
    """``a = (p / slot_ns) * mean(S)``."""

    average, _ = _moments(services)
    return p / slot_ns * average


def erlang_c(servers: int, erlangs: Fraction) -> Fraction:
    """The wait probability of M/M/``servers`` with ``erlangs`` of traffic."""

    servers = checked_replicas(servers)
    if type(erlangs) is not Fraction or not 0 < erlangs < servers:
        raise DispatchError("the traffic must be a Fraction in (0, servers)")
    blocking = Fraction(1)
    for count in range(1, servers + 1):
        blocking = erlangs * blocking / (count + erlangs * blocking)
    return servers * blocking / (servers - erlangs * (1 - blocking))


def split_mean_wait(
    p: Fraction, slot_ns: int, services: Sequence[int], replicas: int
) -> Fraction:
    """The M/G/1 mean wait of each replica of a random split."""

    replicas = checked_replicas(replicas)
    _, second = _moments(services)
    rate = p / slot_ns / replicas
    rho = offered_erlangs(p, slot_ns, services) / replicas
    if rho >= 1:
        raise DispatchError("the load of each replica must be below 1")
    return rate * second / (2 * (1 - rho))


def central_mean_wait(
    p: Fraction, slot_ns: int, services: Sequence[int], replicas: int
) -> Fraction:
    """The Allen-Cunneen mean wait of one central queue on ``replicas``."""

    average, second = _moments(services)
    erlangs = offered_erlangs(p, slot_ns, services)
    probability = erlang_c(replicas, erlangs)
    return probability * second / (2 * average * (replicas - erlangs))
