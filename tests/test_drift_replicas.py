"""Tests of the replica runs on a fleet whose speeds change."""

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.drift_replicas import (
    DRIFT_RULE,
    POLICIES,
    REFERENCE_RULES,
    run_drift,
)
from ai_journey.drift_schedule import checked_scenario
from ai_journey.speeds_replicas import run_speeds

ARRIVALS = (0, 1, 2, 3, 10, 11, 12, 30)
SERVICES = (6, 2, 5, 1, 4, 7, 3, 2)
# Replica 1 becomes twice as slow at T = 10, the arrival of request 4.
SLOWER = checked_scenario("slower", [1, 1], [1, 2])
CHANGE = 10


def test_each_reference_policy_has_a_rule():
    assert set(REFERENCE_RULES) <= set(POLICIES)
    assert "start[i] >= T" in DRIFT_RULE
    assert "in_replica[i]" in DRIFT_RULE


def test_shortest_queue_by_hand():
    # Request 4 starts at 10 on replica 1, so it takes 4 * 2 ns.
    run = run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "shortest-queue")

    assert run.assigned == (0, 1, 0, 1, 1, 0, 0, 0)
    assert run.work == (6, 2, 5, 1, 8, 7, 3, 2)
    assert run.starts == (0, 1, 6, 3, 10, 11, 18, 30)
    assert run.waits == (0, 0, 4, 0, 0, 0, 6, 0)
    assert run.finishes == (6, 3, 11, 4, 18, 18, 21, 32)
    assert run.sojourns == (6, 2, 9, 1, 8, 7, 9, 2)
    assert run.in_replica == (0, 0, 1, 0, 0, 0, 1, 0)
    assert run.per_replica == (5, 3)
    assert run.busy_ns == (23, 11)
    assert run.estimates is None and run.estimates_at_change is None


def test_stale_weighted_round_robin_keeps_the_weights_of_before():
    # The weights before are 1 and 1, so the requests alternate. Request 5
    # starts at 11 on the slow replica and takes 7 * 2 ns.
    run = run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "stale-weighted-round-robin")

    assert run.assigned == (0, 1, 0, 1, 0, 1, 0, 1)
    assert run.work == (6, 2, 5, 1, 4, 14, 3, 4)
    assert run.waits == (0, 0, 4, 0, 1, 0, 3, 0)
    assert run.finishes == (6, 3, 11, 4, 15, 25, 18, 34)


def test_current_expected_delay_uses_the_factors_at_the_arrival():
    # Request 4 arrives at T and sees the scores 2 * 1 and 1 * 2, so the tie
    # goes to replica 0. Request 6 sees 3 * 1 and 1 * 2 and goes to replica 1.
    run = run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "current-expected-delay")

    assert run.assigned == (0, 1, 0, 1, 0, 0, 1, 0)
    assert run.work == (6, 2, 5, 1, 4, 7, 6, 2)
    assert run.waits == (0, 0, 4, 0, 1, 4, 0, 0)
    assert run.finishes == (6, 3, 11, 4, 15, 22, 18, 32)


def test_stale_expected_delay_on_equal_replicas_is_shortest_queue():
    # Before the change, each factor is 1, so each score is c[r] + 1.
    stale = run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "stale-expected-delay")
    queue = run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "shortest-queue")

    assert stale.assigned == queue.assigned
    assert stale.waits == queue.waits


def test_a_request_that_arrives_before_the_change_can_start_after_it():
    # Replica 0 becomes slow at T = 3. Request 2 arrives at 2, starts at 6
    # behind request 0, and takes 5 * 2 ns.
    scenario = checked_scenario("first", [1, 1], [2, 1])
    run = run_drift(ARRIVALS, SERVICES, scenario, 3, "shortest-queue")

    assert run.assigned[:3] == (0, 1, 0)
    assert run.starts[2] == 6
    assert run.work[:3] == (6, 2, 10)


def test_a_change_after_the_last_start_gives_the_speeds_run():
    scenario = checked_scenario("late", [1, 2], [2, 1])
    for policy, speeds in (
        ("shortest-queue", "shortest-queue"),
        ("stale-weighted-round-robin", "weighted-round-robin"),
        ("stale-expected-delay", "shortest-expected-delay"),
        ("current-expected-delay", "shortest-expected-delay"),
    ):
        run = run_drift(ARRIVALS, SERVICES, scenario, 10**6, policy)
        other = run_speeds(ARRIVALS, SERVICES, (1, 2), speeds)
        assert run.assigned == other.assigned
        assert run.waits == other.waits
        assert run.sojourns == other.sojourns


def test_bad_input_is_refused():
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "random")
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES[:-1], SLOWER, CHANGE, "shortest-queue")
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES, SLOWER, -1, "shortest-queue")
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES, (1, 2), CHANGE, "shortest-queue")
