"""Tests of the per-replica load and the queueing models."""

from fractions import Fraction
from math import factorial

import pytest

from ai_journey.arrivals_load import pk_mean_wait
from ai_journey.arrivals_load import probability_for_load as one_server_probability
from ai_journey.dispatch_draws import DispatchError
from ai_journey.dispatch_load import (
    central_mean_wait,
    erlang_c,
    offered_erlangs,
    probability_for_load,
    split_mean_wait,
)

SERVICES = (700, 900, 1000, 1100, 1300, 2000)
SLOT = 100
# The mean is 200 and the second moment is 80000 = 2 * 200**2, as for
# exponential service times.
EXPONENTIAL = (100, 100, 100, 100, 600)


def direct_erlang_c(servers, erlangs):
    top = erlangs**servers / factorial(servers) * servers / (servers - erlangs)
    below = sum(erlangs**k / Fraction(factorial(k)) for k in range(servers))
    return top / (below + top)


def test_erlang_c_with_one_server_is_the_load():
    for erlangs in (Fraction(1, 10), Fraction(1, 2), Fraction(19, 20)):
        assert erlang_c(1, erlangs) == erlangs


def test_erlang_c_of_two_servers_at_half_load_is_one_third():
    # For M/M/2 at load rho, the wait probability is 2 rho**2 / (1 + rho).
    assert erlang_c(2, Fraction(1)) == Fraction(1, 3)


@pytest.mark.parametrize("servers", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("load", ["0.5", "0.8", "0.95"])
def test_the_recursion_matches_the_direct_sum(servers, load):
    erlangs = servers * Fraction(load)

    assert erlang_c(servers, erlangs) == direct_erlang_c(servers, erlangs)


def test_the_slot_probability_gives_the_load_of_each_replica():
    rho = Fraction("0.8")
    p = probability_for_load(rho, 4, SLOT, SERVICES)

    assert p == rho * 4 * SLOT / Fraction(sum(SERVICES), len(SERVICES))
    assert offered_erlangs(p, SLOT, SERVICES) == 4 * rho
    assert probability_for_load(rho, 1, SLOT, SERVICES) == one_server_probability(
        rho, SLOT, SERVICES
    )


def test_one_server_gives_the_pollaczek_khinchine_wait_for_both_models():
    p = probability_for_load(Fraction("0.8"), 1, SLOT, SERVICES)

    assert central_mean_wait(p, SLOT, SERVICES, 1) == pk_mean_wait(p, SLOT, SERVICES)
    assert split_mean_wait(p, SLOT, SERVICES, 1) == pk_mean_wait(p, SLOT, SERVICES)


def test_split_queues_wait_as_one_server_at_the_same_load():
    # A random split of Poisson arrivals gives each replica Poisson arrivals
    # at the rate lambda / n, so each replica is an M/G/1 queue at load rho.
    one = probability_for_load(Fraction("0.8"), 1, SLOT, SERVICES)
    for replicas in (2, 4, 8):
        p = probability_for_load(Fraction("0.8"), replicas, SLOT, SERVICES)
        assert split_mean_wait(p, SLOT, SERVICES, replicas) == pk_mean_wait(
            one, SLOT, SERVICES
        )


def test_exponential_moments_give_the_erlang_c_wait_of_m_m_c():
    for replicas in (1, 2, 4):
        p = probability_for_load(Fraction("0.9"), replicas, 1, EXPONENTIAL)
        erlangs = offered_erlangs(p, 1, EXPONENTIAL)
        exact = erlang_c(replicas, erlangs) * 200 / (replicas - erlangs)
        assert central_mean_wait(p, 1, EXPONENTIAL, replicas) == exact


def test_a_central_queue_waits_less_with_more_servers_at_one_load():
    waits = [
        central_mean_wait(
            probability_for_load(Fraction("0.8"), replicas, SLOT, SERVICES),
            SLOT,
            SERVICES,
            replicas,
        )
        for replicas in range(1, 9)
    ]

    assert waits == sorted(waits, reverse=True)
    assert len(set(waits)) == len(waits)


@pytest.mark.parametrize(
    "rho,replicas,slot_ns",
    [
        (Fraction(1), 2, SLOT),
        (Fraction(0), 2, SLOT),
        (Fraction("0.8"), 0, SLOT),
        (Fraction("0.8"), 2, 0),
        (0.8, 2, SLOT),
        # The slot is too long: p would be above 1.
        (Fraction("0.8"), 8, 10**6),
    ],
)
def test_bad_loads_are_refused(rho, replicas, slot_ns):
    with pytest.raises(DispatchError):
        probability_for_load(rho, replicas, slot_ns, SERVICES)


def test_erlang_c_needs_fewer_erlangs_than_servers():
    with pytest.raises(DispatchError):
        erlang_c(2, Fraction(2))
