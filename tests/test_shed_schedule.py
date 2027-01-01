"""Tests of the open-loop arrivals at offered loads above and below 1."""

from fractions import Fraction

import pytest

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_draws import DispatchError
from ai_journey.shed_schedule import (
    LOAD_RULE,
    MAX_LOAD,
    offered_arrivals,
    probability_for_load,
)

SAMPLES = (1000, 3000)


def test_the_rule_gives_the_probability_of_n_equal_replicas():
    assert "p = rho * n * slot_ns / mean(S)" in LOAD_RULE
    assert "open-loop" in LOAD_RULE


def test_the_probability_grows_with_the_load_and_the_replicas():
    assert probability_for_load(Fraction(1), 4, 100, SAMPLES) == Fraction(1, 5)
    assert probability_for_load(Fraction(13, 10), 4, 100, SAMPLES) == Fraction(13, 50)
    assert probability_for_load(Fraction(7, 10), 1, 100, SAMPLES) == Fraction(7, 200)


def test_a_load_above_one_is_allowed_up_to_the_maximum():
    assert MAX_LOAD == 2
    assert probability_for_load(MAX_LOAD, 4, 100, SAMPLES) == Fraction(2, 5)
    with pytest.raises(DispatchError, match="offered load"):
        probability_for_load(Fraction(201, 100), 4, 100, SAMPLES)
    with pytest.raises(DispatchError, match="offered load"):
        probability_for_load(Fraction(0), 4, 100, SAMPLES)
    with pytest.raises(DispatchError, match="offered load"):
        probability_for_load(1.0, 4, 100, SAMPLES)


def test_a_slot_that_is_too_long_is_refused():
    with pytest.raises(DispatchError, match="shorter slot"):
        probability_for_load(Fraction(1), 4, 1000, SAMPLES)


@pytest.mark.parametrize(
    "replicas, slot, samples",
    [(0, 100, SAMPLES), (4, 0, SAMPLES), (4, 100, ()), (4, 100, (0, 5))],
)
def test_bad_inputs_are_refused(replicas, slot, samples):
    with pytest.raises(DispatchError):
        probability_for_load(Fraction(1), replicas, slot, samples)


def test_the_arrivals_are_the_seeded_slots_of_the_arrivals_lab():
    p, times = offered_arrivals(7, 50, 100, Fraction(6, 5), 4, SAMPLES)

    assert p == Fraction(6, 25)
    assert times == arrival_times(7, 50, 100, p)
    assert len(times) == 50 and list(times) == sorted(times)
