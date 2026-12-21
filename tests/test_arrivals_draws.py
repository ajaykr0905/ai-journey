"""Tests of the seeded Bernoulli-slot arrivals."""

from fractions import Fraction
from hashlib import sha256

import pytest

from ai_journey.arrivals_draws import (
    ArrivalsError,
    arrival_times,
    gaps,
    slot_has_arrival,
)


def test_a_slot_draw_matches_its_written_rule():
    p = Fraction(1, 4)
    for slot in range(200):
        digest = sha256(f"87:arrival:{slot}".encode()).digest()
        u = int.from_bytes(digest[:8], "big")
        assert slot_has_arrival(87, slot, p) == (u < 2**62)


def test_arrivals_are_slot_multiples_in_increasing_order():
    times = arrival_times(87, 50, 1000, Fraction(1, 10))

    assert len(times) == 50
    assert all(time % 1000 == 0 for time in times)
    assert list(times) == sorted(set(times))
    assert all(gap >= 1000 for gap in gaps(times))


def test_the_same_inputs_give_the_same_times_and_a_new_seed_does_not():
    first = arrival_times(87, 40, 500, Fraction(1, 8))

    assert first == arrival_times(87, 40, 500, Fraction(1, 8))
    assert first != arrival_times(88, 40, 500, Fraction(1, 8))
    # A shorter run is a prefix of a longer run.
    assert arrival_times(87, 10, 500, Fraction(1, 8)) == first[:10]


def test_the_mean_gap_is_near_slot_ns_over_p():
    times = arrival_times(87, 2000, 1, Fraction(1, 20))
    mean = Fraction(sum(gaps(times)), len(times) - 1)

    # The mean of 1999 geometric gaps with mean 20 is within 10 percent.
    assert Fraction(18) < mean < Fraction(22)


@pytest.mark.parametrize(
    "arguments",
    [
        (87, 10, 1000, 0.1),
        (87, 10, 1000, Fraction(0)),
        (87, 10, 1000, Fraction(1)),
        (87, 0, 1000, Fraction(1, 2)),
        (87, 10, 0, Fraction(1, 2)),
        (-1, 10, 1000, Fraction(1, 2)),
        (True, 10, 1000, Fraction(1, 2)),
    ],
)
def test_bad_inputs_are_refused(arguments):
    with pytest.raises(ArrivalsError):
        arrival_times(*arguments)
