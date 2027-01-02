"""Tests of the recovery time after the pulse."""

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.retry_phases import by_request
from ai_journey.retry_pulse import Pulse, pulse_requests
from ai_journey.retry_recovery import RECOVERY_RULE, recovery_ns
from ai_journey.retry_replicas import run_retry

ARRIVALS = tuple(range(0, 200, 10))
REQUESTS = pulse_requests(ARRIVALS, Pulse(1, 2, 4))


def grouped(policy, retries=3):
    run = run_retry(REQUESTS.times, (7,) * len(REQUESTS.times), 1, 12, retries, policy)
    return by_request(run)


def test_the_fleet_recovers_when_l_first_tries_succeed_in_a_row():
    # One replica, 7 ns of work per request, one arrival each 10 ns: the
    # load is 0.7. The pulse puts 4 requests at 10, and with no retry the
    # queue drains 3 ns for each arrival. The arrival at 70 is the first
    # that succeeds again.
    found = grouped("no-retry")
    first = [not items[0].timed_out for items in found]

    assert REQUESTS.end_ns == 20
    assert first[:11] == [True, True] + [False] * 8 + [True]
    assert all(first[10:])
    assert recovery_ns(found, REQUESTS, 3) == 50
    assert recovery_ns(found, REQUESTS, 13) == 50
    assert recovery_ns(found, REQUESTS, 14) is None
    assert "null if no such i exists" in RECOVERY_RULE


def test_immediate_retries_keep_the_fleet_from_recovery():
    # Three retries of each timed-out request make the load 4 * 0.7 > 1,
    # so the queue never drains after the pulse.
    found = grouped("immediate")

    assert recovery_ns(found, REQUESTS, 1) is None
    assert sum(len(items) for items in found) == 86


def test_a_bad_run_length_is_refused():
    with pytest.raises(DispatchError):
        recovery_ns(grouped("no-retry"), REQUESTS, 0)
