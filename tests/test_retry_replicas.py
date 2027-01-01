"""Tests of the fleet and the runs of the retry storms lab."""

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.retry_replicas import FLEET_RULE, Attempt, Fleet


def test_an_attempt_goes_to_the_fewest_held_and_keeps_fifo_order():
    fleet = Fleet(2, 10)

    first = fleet.send(0, 0, 0, 8)
    second = fleet.send(1, 0, 1, 8)
    third = fleet.send(2, 0, 2, 8)

    assert first == Attempt(0, 0, 0, 0, 0, 8, 8, False)
    assert second.replica == 1 and second.finish_ns == 9
    # Both replicas hold one attempt, so the lowest index gets the third.
    assert third == Attempt(2, 0, 2, 0, 8, 16, 8, True)
    assert fleet.held(8) == [1, 1]
    assert "no cancel" in FLEET_RULE


def test_an_abandoned_attempt_still_delays_the_attempts_behind_it():
    fleet = Fleet(1, 5)

    slow = fleet.send(0, 0, 0, 20)
    retry = fleet.send(0, 1, 5, 20)

    assert slow.timed_out and slow.finish_ns == 20
    assert retry.start_ns == 20 and retry.finish_ns == 40 and retry.timed_out


def test_a_finish_at_the_timeout_succeeds():
    fleet = Fleet(1, 5)

    assert not fleet.send(0, 0, 0, 5).timed_out
    assert fleet.send(1, 0, 1, 5).timed_out is True


def test_a_bad_fleet_or_a_send_back_in_time_is_refused():
    with pytest.raises(DispatchError):
        Fleet(0, 5)
    with pytest.raises(DispatchError):
        Fleet(2, 0)
    fleet = Fleet(2, 5)
    fleet.send(0, 0, 10, 1)
    with pytest.raises(DispatchError):
        fleet.send(1, 0, 9, 1)
