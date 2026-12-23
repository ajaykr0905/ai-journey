"""Tests of the replica fleets of unequal speed."""

from fractions import Fraction
from math import gcd

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.dispatch_replicas import MAX_REPLICAS
from ai_journey.speeds_fleet import (
    FLEET_RULE,
    MAX_FACTOR,
    capacity,
    checked_fleet,
    weights,
)


def test_a_fleet_of_equal_replicas_has_one_unit_of_capacity_for_each():
    assert checked_fleet([1, 1, 1, 1]) == (1, 1, 1, 1)
    assert capacity((1, 1, 1, 1)) == 4
    assert weights((1, 1, 1, 1)) == (1, 1, 1, 1)


@pytest.mark.parametrize(
    ("fleet", "total", "expected"),
    [
        ((1, 1, 1, 2), Fraction(7, 2), (2, 2, 2, 1)),
        ((1, 1, 2, 2), Fraction(3), (2, 2, 1, 1)),
        ((1, 1, 1, 4), Fraction(13, 4), (4, 4, 4, 1)),
        ((2, 4), Fraction(3, 4), (2, 1)),
        ((3, 2), Fraction(5, 6), (2, 3)),
        ((2, 2), Fraction(1), (1, 1)),
    ],
)
def test_the_capacity_is_the_sum_of_speeds_and_the_weights_are_in_their_ratio(
    fleet, total, expected
):
    assert capacity(fleet) == total
    assert weights(fleet) == expected
    # The weights are the smallest integers in the ratio of the speeds.
    assert len({weight * factor for weight, factor in zip(expected, fleet)}) == 1
    assert gcd(*expected) == 1


@pytest.mark.parametrize(
    "value",
    [
        [],
        [0],
        [MAX_FACTOR + 1],
        [1, -1],
        [1.0],
        [True],
        "12",
        (1, "2"),
        [1] * (MAX_REPLICAS + 1),
        None,
    ],
)
def test_a_fleet_must_hold_integer_factors_in_range(value):
    with pytest.raises(DispatchError):
        checked_fleet(value)


def test_the_largest_fleet_is_accepted():
    fleet = [MAX_FACTOR] * MAX_REPLICAS

    assert checked_fleet(fleet) == tuple(fleet)
    assert capacity(tuple(fleet)) == Fraction(MAX_REPLICAS, MAX_FACTOR)
    assert weights(tuple(fleet)) == (1,) * MAX_REPLICAS


def test_the_rule_names_the_service_time_the_capacity_and_the_weights():
    for words in ("s * f[j]", "speed[j] = 1 / f[j]", "capacity", "lcm(f) / f[j]"):
        assert words in FLEET_RULE, words
