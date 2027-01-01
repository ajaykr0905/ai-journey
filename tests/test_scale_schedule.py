"""Tests of the arrivals whose rate steps up and later steps down."""

from fractions import Fraction

import pytest

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_draws import DispatchError
from ai_journey.scale_schedule import (
    STEP_RULE,
    Step,
    checked_steps,
    slot_probability,
    starts,
    step_up_ns,
    stepped_arrivals,
)

SAMPLES = (1000, 3000)
STEPS = (
    Step(100_000, Fraction(1, 2)),
    Step(200_000, Fraction(3, 2)),
    Step(100_000, Fraction(1, 2)),
)


def test_the_rule_names_the_probability_and_the_step_up():
    assert "p = a * slot_ns / mean(S)" in STEP_RULE
    assert "the step up is the start of the first step" in STEP_RULE


def test_each_step_starts_after_the_one_before():
    assert starts(STEPS) == (0, 100_000, 300_000)
    assert step_up_ns(STEPS) == 100_000


def test_the_probability_brings_the_offered_work():
    assert slot_probability(Fraction(3, 2), 100, Fraction(2000)) == Fraction(3, 40)
    with pytest.raises(DispatchError, match="shorter slot"):
        slot_probability(Fraction(40), 100, Fraction(2000))


def test_a_flat_step_uses_the_draws_of_the_arrivals_lab():
    flat = (Step(1_000_000, Fraction(1, 2)), Step(1_000_000, Fraction(1)))
    times = stepped_arrivals(7, flat, 100, SAMPLES)
    first = [time for time in times if time < 1_000_000]

    p = Fraction(1, 2) * 100 / 2000
    assert tuple(first) == arrival_times(7, len(first), 100, p)
    assert list(times) == sorted(set(times))
    assert all(time % 100 == 0 for time in times)


def test_the_high_step_holds_more_arrivals_per_ns():
    times = stepped_arrivals(3, STEPS, 100, SAMPLES)
    low = sum(1 for time in times if time < 100_000 or time >= 300_000)
    high = sum(1 for time in times if 100_000 <= time < 300_000)

    # The high step has the span of both low steps and three times their rate.
    assert high > 2 * low
    assert times[-1] < 400_000


@pytest.mark.parametrize(
    "steps",
    [
        (STEPS[0],),
        (Step(100_050, Fraction(1)), Step(100, Fraction(2))),
        (Step(0, Fraction(1)), Step(100, Fraction(2))),
        (Step(100, Fraction(0)), Step(100, Fraction(2))),
        (Step(100, 1), Step(100, Fraction(2))),
        (Step(100, Fraction(2)), Step(100, Fraction(1))),
        (Step(10**9, Fraction(1)), Step(100, Fraction(2))),
    ],
)
def test_a_bad_schedule_is_refused(steps):
    with pytest.raises(DispatchError):
        checked_steps(steps, 100)
