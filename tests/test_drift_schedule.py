"""Tests of the fleets whose slowdown factors change once during the run."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.drift_schedule import (
    SCENARIO_RULE,
    Scenario,
    change_time,
    checked_scenario,
)

SLOW_DOWN = checked_scenario("slow-down", [1, 1, 1, 1], [1, 1, 1, 4])
MOVE = checked_scenario("move", [1, 1, 1, 4], [4, 1, 1, 1])


def test_the_rule_names_the_change_and_the_load_fleet():
    assert "start[i] < T" in SCENARIO_RULE
    assert "s[i] * after[r]" in SCENARIO_RULE
    assert "the smaller capacity" in SCENARIO_RULE
    assert "T = a[k]" in SCENARIO_RULE


def test_a_scenario_keeps_its_two_fleets():
    assert SLOW_DOWN == Scenario("slow-down", (1, 1, 1, 1), (1, 1, 1, 4))
    assert SLOW_DOWN.replicas == 4
    assert SLOW_DOWN.changed == (3,)
    assert MOVE.changed == (0, 3)


def test_the_factors_change_at_the_change_time():
    assert SLOW_DOWN.factors(99, 100) == (1, 1, 1, 1)
    assert SLOW_DOWN.factors(100, 100) == (1, 1, 1, 4)
    assert SLOW_DOWN.factors(101, 100) == (1, 1, 1, 4)
    assert MOVE.factors(0, 100) == (1, 1, 1, 4)
    assert MOVE.factors(100, 100) == (4, 1, 1, 1)


def test_the_load_uses_the_fleet_with_the_smaller_capacity():
    # 1-1-1-1 has the capacity 4 and 1-1-1-4 has 13/4.
    assert SLOW_DOWN.capacity == Fraction(13, 4)
    assert SLOW_DOWN.load_fleet == (1, 1, 1, 4)
    assert checked_scenario("up", [1, 1, 1, 4], [1, 1, 1, 1]).load_fleet == (
        1,
        1,
        1,
        4,
    )
    # On a tie, the fleet before the change gives the load.
    assert MOVE.capacity == Fraction(13, 4)
    assert MOVE.load_fleet == (1, 1, 1, 4)


def test_the_change_time_is_the_arrival_of_the_change_request():
    arrivals = (0, 10, 30, 60)

    assert change_time(arrivals, 2) == 30
    assert change_time(arrivals, 1) == 10
    for bad in (0, 4, -1, True, 1.0):
        with pytest.raises(DispatchError):
            change_time(arrivals, bad)


@pytest.mark.parametrize(
    ("name", "before", "after"),
    [
        ("Slow Down", [1, 1], [1, 2]),
        ("same", [1, 2], [1, 2]),
        ("size", [1, 1], [1, 1, 2]),
        ("zero", [0, 1], [1, 1]),
        ("big", [1, 1], [1, 17]),
        ("text", "11", [1, 1]),
        ("float", [1, 1], [1, 2.0]),
    ],
)
def test_a_bad_scenario_is_refused(name, before, after):
    with pytest.raises(DispatchError):
        checked_scenario(name, before, after)
