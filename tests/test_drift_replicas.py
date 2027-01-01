"""Tests of the replica runs on a fleet whose speeds change."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.drift_replicas import (
    DRIFT_RULE,
    LEARNED_RULES,
    POLICIES,
    REFERENCE_RULES,
    run_drift,
)
from ai_journey.drift_schedule import checked_scenario
from ai_journey.learned_replicas import run_learned
from ai_journey.speeds_replicas import run_speeds

ARRIVALS = (0, 1, 2, 3, 10, 11, 12, 30)
SERVICES = (6, 2, 5, 1, 4, 7, 3, 2)
# Replica 1 becomes twice as slow at T = 10, the arrival of request 4.
SLOWER = checked_scenario("slower", [1, 1], [1, 2])
CHANGE = 10
HALF = Fraction(1, 2)


def test_each_policy_has_a_rule():
    assert POLICIES == tuple(REFERENCE_RULES) + tuple(LEARNED_RULES)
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


def test_learned_expected_delay_by_hand():
    # At T = 10, the balancer has the work times 2 and 1 of replica 1 and 6
    # of replica 0, so e = (6, 2). Request 5 sees e = (6, 2) and the scores
    # 1 * 6 and 2 * 2, so it goes to the replica that is now slow.
    run = run_drift(
        ARRIVALS, SERVICES, SLOWER, CHANGE, "learned-expected-delay", alpha=HALF
    )

    assert run.assigned == (0, 1, 0, 1, 1, 1, 0, 0)
    assert run.work == (6, 2, 5, 1, 8, 14, 3, 2)
    assert run.waits == (0, 0, 4, 0, 0, 7, 0, 0)
    assert run.estimates_at_change == (6, 2)
    # The work times 8 and 14 of the slow replica move e[1] to 5 and then 9.
    assert run.estimates == (3, 9)


def test_peak_ewma_learns_the_response_times():
    # The response time 9 of request 2 sets e[0] = 9 at once, so request 6
    # goes to replica 1 and waits behind request 5.
    run = run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "peak-ewma", alpha=HALF)

    assert run.assigned == (0, 1, 0, 1, 1, 1, 1, 0)
    assert run.waits == (0, 0, 4, 0, 0, 7, 20, 0)
    assert run.estimates_at_change == (6, 2)
    assert run.estimates == (5, 26)


def test_learned_weighted_round_robin_by_hand():
    # At T = 10, e = (6, 2) gives the weights 333333 and 10**6, so requests 4
    # and 5 go to the replica that is now slow. Request 7 sees e = (4, 5).
    run = run_drift(
        ARRIVALS, SERVICES, SLOWER, CHANGE, "learned-weighted-round-robin", alpha=HALF
    )

    assert run.assigned == (0, 1, 0, 1, 1, 1, 0, 1)
    assert run.waits == (0, 0, 4, 0, 0, 7, 0, 2)
    assert run.estimates_at_change == (6, 2)
    assert run.estimates == (4, 7)


def test_probed_expected_delay_by_hand():
    # With P = 4, requests 3 and 7 are probes. Request 3 goes to replica 0,
    # which has sent no response yet. Request 7 goes to replica 0 too: its
    # last response has the finish 15, and that of replica 1 has 18.
    run = run_drift(
        ARRIVALS,
        SERVICES,
        SLOWER,
        CHANGE,
        "probed-expected-delay",
        alpha=HALF,
        probe_every=4,
    )

    assert run.assigned == (0, 1, 0, 0, 1, 1, 0, 0)
    assert run.waits == (0, 0, 4, 8, 0, 7, 0, 0)
    assert run.estimates_at_change == (6, 2)
    assert run.estimates == (3, 9)


def test_a_probe_period_longer_than_the_run_gives_learned_expected_delay():
    probed = run_drift(
        ARRIVALS,
        SERVICES,
        SLOWER,
        CHANGE,
        "probed-expected-delay",
        alpha=HALF,
        probe_every=9,
    )
    learned = run_drift(
        ARRIVALS, SERVICES, SLOWER, CHANGE, "learned-expected-delay", alpha=HALF
    )

    assert probed.assigned == learned.assigned
    assert probed.estimates == learned.estimates
    assert "i mod P = P - 1" in LEARNED_RULES["probed-expected-delay"]


def test_the_estimates_at_the_change_hold_the_responses_up_to_the_change():
    # No arrival comes at or after T = 20, so the run records the estimates
    # of the responses with finish <= 20 after the last arrival.
    arrivals, services = (0, 1), (5, 30)
    run = run_drift(
        arrivals, services, SLOWER, 20, "learned-expected-delay", alpha=HALF
    )

    assert run.finishes == (5, 31)
    assert run.estimates_at_change == (5, None)
    assert run.estimates == (5, 30)


def test_a_late_change_gives_the_run_of_the_learned_speeds_lab():
    scenario = checked_scenario("late", [1, 2], [2, 1])
    for policy in LEARNED_RULES:
        if policy == "probed-expected-delay":
            continue
        run = run_drift(ARRIVALS, SERVICES, scenario, 10**6, policy, alpha=HALF)
        other = run_learned(ARRIVALS, SERVICES, (1, 2), policy, HALF)
        assert run.assigned == other.run.assigned
        assert run.sojourns == other.run.sojourns
        assert run.estimates == run.estimates_at_change == other.estimates


def test_bad_input_is_refused():
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "random")
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES[:-1], SLOWER, CHANGE, "shortest-queue")
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES, SLOWER, -1, "shortest-queue")
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES, (1, 2), CHANGE, "shortest-queue")
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "peak-ewma")
    with pytest.raises(DispatchError):
        run_drift(ARRIVALS, SERVICES, SLOWER, CHANGE, "shortest-queue", alpha=HALF)
    for period in (None, 1, 0, True):
        with pytest.raises(DispatchError):
            run_drift(
                ARRIVALS,
                SERVICES,
                SLOWER,
                CHANGE,
                "probed-expected-delay",
                alpha=HALF,
                probe_every=period,
            )
    with pytest.raises(DispatchError):
        run_drift(
            ARRIVALS, SERVICES, SLOWER, CHANGE, "peak-ewma", alpha=HALF, probe_every=4
        )
