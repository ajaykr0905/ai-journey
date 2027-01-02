"""Tests of the hedge delays and the service times of the hedge copies."""

from hashlib import sha256

import pytest

from ai_journey.dispatch_draws import DispatchError, sample_index
from ai_journey.hedge_delays import (
    COPY_RULE,
    DELAY_RULE,
    NO_HEDGE,
    copy_index,
    copy_times,
    hedge_delay,
)

SOJOURNS = (40, 10, 30, 20, 50, 60, 70, 80, 90, 100)


def test_the_delay_is_the_nearest_rank_of_the_unhedged_sojourns():
    assert hedge_delay(SOJOURNS, "50") == 50
    assert hedge_delay(SOJOURNS, "90") == 90
    assert hedge_delay(SOJOURNS, "95") == 100
    assert NO_HEDGE == "none" and "nearest-rank" in DELAY_RULE


def test_a_delay_needs_sojourn_times():
    with pytest.raises(DispatchError):
        hedge_delay((), "50")


def test_the_copy_draw_follows_its_rule():
    digest = sha256(b"1221:hedge:7:0").digest()
    value = int.from_bytes(digest[:8], "big")

    assert value < 2**64 - 2**64 % 24
    assert copy_index(1221, 7, 24) == value % 24
    assert "{seed}:hedge:{i}" in COPY_RULE


def test_the_copy_times_are_draws_of_their_own():
    samples = tuple(range(100, 124))
    copies = copy_times(1221, 200, samples)
    firsts = tuple(samples[sample_index(1221, i, 24)] for i in range(200))

    assert len(copies) == 200 and set(copies) <= set(samples)
    assert copies != firsts
    assert sum(a == b for a, b in zip(copies, firsts)) < 40


def test_the_copies_need_samples_and_a_good_seed():
    with pytest.raises(DispatchError):
        copy_times(1221, 3, ())
    with pytest.raises(DispatchError):
        copy_index(-1, 0, 3)
