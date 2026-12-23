"""Tests of the load and the split-queue model of a fleet of unequal speed."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.dispatch_load import split_mean_wait as equal_fleet_wait
from ai_journey.speeds_model import (
    MODEL_RULE,
    SPLITS,
    probability_for_load,
    replica_loads,
    split_mean_wait,
    split_rates,
    split_waits,
)

# E[S] = 3 and E[S**2] = (4 + 16) / 2 = 10.
SERVICES = (2, 4)
FLEET = (1, 2)


def test_the_rule_names_the_capacity_and_both_splits():
    assert SPLITS == ("equal", "weighted")
    assert "C = sum(1 / f[r])" in MODEL_RULE
    assert "f[r]**2" in MODEL_RULE


def test_the_probability_gives_the_load_of_the_capacity():
    # C = 1 + 1/2, so p = (1/2) * (3/2) * 1 / 3.
    assert probability_for_load(Fraction(1, 2), FLEET, 1, SERVICES) == Fraction(1, 4)


def test_an_equal_split_by_hand():
    p = Fraction(1, 4)

    assert split_rates(p, 1, FLEET, "equal") == (Fraction(1, 8), Fraction(1, 8))
    assert replica_loads(p, 1, SERVICES, FLEET, "equal") == (
        Fraction(3, 8),
        Fraction(3, 4),
    )
    # W[0] = (1/8) * 10 / (2 * 5/8) and W[1] = (1/8) * 4 * 10 / (2 * 1/4).
    assert split_waits(p, 1, SERVICES, FLEET, "equal") == (Fraction(1), Fraction(10))
    assert split_mean_wait(p, 1, SERVICES, FLEET, "equal") == Fraction(11, 2)


def test_a_weighted_split_gives_each_replica_the_load_of_the_fleet():
    p = Fraction(1, 4)

    assert split_rates(p, 1, FLEET, "weighted") == (Fraction(1, 6), Fraction(1, 12))
    assert replica_loads(p, 1, SERVICES, FLEET, "weighted") == (
        Fraction(1, 2),
        Fraction(1, 2),
    )
    assert split_waits(p, 1, SERVICES, FLEET, "weighted") == (
        Fraction(5, 3),
        Fraction(10, 3),
    )
    assert split_mean_wait(p, 1, SERVICES, FLEET, "weighted") == Fraction(20, 9)


def test_an_overloaded_replica_has_no_wait():
    # At the fleet load 4/5 an equal split gives replica 1 the load 6/5.
    p = probability_for_load(Fraction(4, 5), FLEET, 1, SERVICES)

    assert replica_loads(p, 1, SERVICES, FLEET, "equal")[1] == Fraction(6, 5)
    assert split_waits(p, 1, SERVICES, FLEET, "equal")[1] is None
    assert split_mean_wait(p, 1, SERVICES, FLEET, "equal") is None
    assert split_mean_wait(p, 1, SERVICES, FLEET, "weighted") is not None


@pytest.mark.parametrize("split", SPLITS)
def test_an_equal_fleet_gives_the_split_wait_of_the_dispatch_lab(split):
    services = (3, 9, 4, 12)
    fleet = (2, 2, 2)
    p = probability_for_load(Fraction(7, 10), fleet, 2, services)
    # The dispatch lab has no factor, so its service times are twice as long.
    doubled = tuple(2 * value for value in services)

    assert split_mean_wait(p, 2, services, fleet, split) == equal_fleet_wait(
        p, 2, doubled, 3
    )


def test_bad_inputs_are_refused():
    with pytest.raises(DispatchError, match="load"):
        probability_for_load(Fraction(1), FLEET, 1, SERVICES)
    with pytest.raises(DispatchError, match="load"):
        probability_for_load(0.5, FLEET, 1, SERVICES)
    with pytest.raises(DispatchError, match="slot probability"):
        probability_for_load(Fraction(1, 2), FLEET, 10, SERVICES)
    with pytest.raises(DispatchError, match="slot_ns"):
        probability_for_load(Fraction(1, 2), FLEET, 0, SERVICES)
    with pytest.raises(DispatchError, match="split"):
        split_rates(Fraction(1, 4), 1, FLEET, "even")
    with pytest.raises(DispatchError):
        split_rates(Fraction(1, 4), 1, (0, 1), "equal")
