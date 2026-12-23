"""Tests of the per-replica estimates that a load balancer learns."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.learned_estimate import ESTIMATE_RULE, Estimates


def test_the_rule_names_the_update_the_peak_and_the_prior():
    assert "e[r] + round(alpha * (v - e[r]))" in ESTIMATE_RULE
    assert "round half to even" in ESTIMATE_RULE
    assert "v > e[r]" in ESTIMATE_RULE
    assert "the mean of the known estimates" in ESTIMATE_RULE


def test_an_estimate_starts_at_the_first_value_and_moves_by_alpha():
    estimates = Estimates(2, Fraction(1, 2))

    estimates.update(0, 8)
    assert estimates.known() == (Fraction(8), None)
    estimates.update(0, 4)
    assert estimates.known() == (Fraction(6), None)
    estimates.update(0, 10)
    assert estimates.known() == (Fraction(8), None)


def test_each_step_rounds_half_to_even_so_the_estimate_stays_an_integer():
    estimates = Estimates(1, Fraction(1, 2))

    # 6 + round(-1/2) = 6, 6 + round(1/2) = 6 and 6 + round(3/2) = 8.
    for value, expected in ((6, 6), (5, 6), (7, 6), (9, 8)):
        estimates.update(0, value)
        assert estimates.known() == (expected,)
        assert type(estimates.known()[0]) is int


def test_the_peak_form_jumps_up_at_once_and_decays_by_alpha():
    estimates = Estimates(1, Fraction(1, 2), peak=True)

    for value, expected in ((8, 8), (4, 6), (10, 10), (2, 6)):
        estimates.update(0, value)
        assert estimates.known() == (Fraction(expected),)


def test_alpha_1_keeps_only_the_last_value():
    estimates = Estimates(1, Fraction(1))

    for value in (5, 9, 3):
        estimates.update(0, value)
        assert estimates.known() == (Fraction(value),)


def test_a_replica_with_no_value_takes_the_mean_of_the_known_estimates():
    estimates = Estimates(3, Fraction(1, 4))

    assert estimates.values() == (Fraction(1), Fraction(1), Fraction(1))
    estimates.update(0, 6)
    assert estimates.values() == (Fraction(6), Fraction(6), Fraction(6))
    estimates.update(1, 13)
    assert estimates.values() == (Fraction(6), Fraction(13), Fraction(19, 2))


def test_bad_inputs_are_refused():
    for alpha in (Fraction(0), Fraction(3, 2), 0.5, 1):
        with pytest.raises(DispatchError, match="alpha"):
            Estimates(2, alpha)
    with pytest.raises(DispatchError, match="replicas"):
        Estimates(0, Fraction(1, 2))
    estimates = Estimates(2, Fraction(1, 2))
    with pytest.raises(DispatchError, match="replica index"):
        estimates.update(2, 5)
    for value in (0, -1, True, 2.0):
        with pytest.raises(DispatchError, match="value"):
            estimates.update(0, value)
