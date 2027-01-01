"""Tests of the fleet and the runs of the retry storms lab."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.retry_policies import backoff_delay, checked_backoff
from ai_journey.retry_replicas import (
    EVENT_RULE,
    FLEET_RULE,
    Attempt,
    Fleet,
    run_retry,
)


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


def test_no_retry_sends_each_request_once():
    run = run_retry((0, 0, 0), (10, 10, 10), 1, 15, 3, "no-retry")

    assert [(item.request, item.number) for item in run.attempts] == [
        (0, 0),
        (1, 0),
        (2, 0),
    ]
    assert [item.timed_out for item in run.attempts] == [False, True, True]


def test_immediate_retries_pile_abandoned_work_on_the_fleet():
    # One replica, tau = 15: request 1 finishes at 20 and times out at 15.
    # Its retry goes out at 15 and waits for the abandoned work.
    run = run_retry((0, 0), (10, 10), 1, 15, 2, "immediate")

    assert [
        (item.request, item.number, item.send_ns, item.finish_ns, item.timed_out)
        for item in run.attempts
    ] == [
        (0, 0, 0, 10, False),
        (1, 0, 0, 20, True),
        (1, 1, 15, 30, False),
    ]
    assert run.of(1) == run.attempts[1:]


def test_backoff_waits_for_the_seeded_delay():
    backoff = checked_backoff(100, 100)
    run = run_retry((0, 0), (10, 10), 1, 15, 1, "backoff", seed=3, backoff=backoff)

    (retry,) = [item for item in run.attempts if item.number == 1]
    assert retry.send_ns == 15 + backoff_delay(3, 1, 1, backoff)


def test_the_budget_refuses_a_retry_above_its_fraction():
    # Four first tries at time 0 on one replica with tau = 15: three time
    # out, and the budget 1/4 of 4 first tries allows one retry.
    run = run_retry((0, 0, 0, 0), (10,) * 4, 1, 15, 3, "budget", ratio=Fraction(1, 4))

    retries = [item for item in run.attempts if item.number > 0]
    assert [(item.request, item.number) for item in retries] == [(1, 1)]
    assert "send (kind 0) before the timeout" in EVENT_RULE


def test_the_retries_stop_at_k():
    run = run_retry((0,) * 3, (10,) * 3, 1, 5, 2, "immediate")

    assert max(item.number for item in run.attempts) == 2
    assert len(run.attempts) == 3 * 3


def test_a_bad_run_is_refused():
    with pytest.raises(DispatchError):
        run_retry((0,), (1,), 1, 5, 1, "hedged")
    with pytest.raises(DispatchError):
        run_retry((1, 0), (1, 1), 1, 5, 1, "immediate")
    with pytest.raises(DispatchError):
        run_retry((0,), (1,), 1, 5, 9, "immediate")
    with pytest.raises(DispatchError):
        run_retry((0,), (1,), 1, 5, 1, "backoff")
