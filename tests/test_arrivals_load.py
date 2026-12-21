"""Tests of the offered load and the Pollaczek-Khinchine mean wait."""

from fractions import Fraction

import pytest

from ai_journey.arrivals_draws import ArrivalsError
from ai_journey.arrivals_load import (
    mean,
    offered_load,
    pk_mean_wait,
    probability_for_load,
    second_moment,
)

SERVICES = (100, 300)


def test_moments_of_two_samples():
    assert mean(SERVICES) == 200
    assert second_moment(SERVICES) == Fraction(100**2 + 300**2, 2)


def test_the_probability_for_a_load_gives_that_load_back():
    for rho in (Fraction(1, 2), Fraction(4, 5), Fraction(19, 20)):
        p = probability_for_load(rho, 10, SERVICES)
        assert offered_load(p, 10, SERVICES) == rho


def test_the_pk_mean_wait_of_deterministic_service_is_the_md1_value():
    # M/D/1: E[W] = rho * S / (2 * (1 - rho)). At rho = 1/2 and S = 200, 100.
    p = probability_for_load(Fraction(1, 2), 10, (200,))

    assert pk_mean_wait(p, 10, (200,)) == 100


def test_the_pk_mean_wait_grows_without_bound_near_full_load():
    waits = [
        pk_mean_wait(probability_for_load(rho, 1, SERVICES), 1, SERVICES)
        for rho in (Fraction(1, 2), Fraction(9, 10), Fraction(99, 100))
    ]

    assert waits[0] < waits[1] < waits[2]
    assert waits[2] == 99 * waits[0]


def test_no_steady_state_at_full_load_or_over():
    p = probability_for_load(Fraction(11, 10), 10, SERVICES)

    assert offered_load(p, 10, SERVICES) == Fraction(11, 10)
    assert pk_mean_wait(p, 10, SERVICES) is None


def test_a_load_that_needs_p_of_1_or_more_is_refused():
    with pytest.raises(ArrivalsError, match="shorter slot"):
        probability_for_load(Fraction(1, 2), 400, SERVICES)
    with pytest.raises(ArrivalsError):
        probability_for_load(Fraction(0), 10, SERVICES)
    with pytest.raises(ArrivalsError):
        mean(())
