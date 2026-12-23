"""Tests of the replica queues of unequal speed and their policies."""

import pytest

from ai_journey.dispatch_draws import DispatchError, choice
from ai_journey.dispatch_replicas import run_dispatch
from ai_journey.speeds_replicas import (
    POLICIES,
    POLICY_RULES,
    SPEEDS_RULE,
    run_speeds,
)

ARRIVALS = (0, 1, 2, 3, 10, 11, 12, 30)
SERVICES = (6, 2, 5, 1, 4, 7, 3, 2)


def test_each_policy_has_a_rule():
    assert set(POLICY_RULES) == set(POLICIES)
    assert "work[i] = s[i] * f[r]" in SPEEDS_RULE


@pytest.mark.parametrize(
    "policy", ["random", "round-robin", "shortest-queue", "least-work"]
)
def test_equal_replicas_give_the_runs_of_the_dispatch_lab(policy):
    run = run_speeds(ARRIVALS, SERVICES, (1, 1, 1), policy, seed=5)
    same = run_dispatch(ARRIVALS, SERVICES, 3, policy, seed=5)

    assert run.assigned == same.assigned
    assert run.starts == same.starts
    assert run.waits == same.waits
    assert run.finishes == same.finishes
    assert run.sojourns == same.sojourns
    assert run.in_replica == same.in_replica
    assert run.work == SERVICES


def test_round_robin_on_a_slow_replica_by_hand():
    # Replica 1 takes twice as long. It gets requests 1, 3, 5 and 7.
    run = run_speeds(ARRIVALS, SERVICES, (1, 2), "round-robin")

    assert run.assigned == (0, 1, 0, 1, 0, 1, 0, 1)
    assert run.work == (6, 4, 5, 2, 4, 14, 3, 4)
    assert run.starts == (0, 1, 6, 5, 11, 11, 15, 30)
    assert run.waits == (0, 0, 4, 2, 1, 0, 3, 0)
    assert run.finishes == (6, 5, 11, 7, 15, 25, 18, 34)
    assert run.sojourns == (6, 4, 9, 4, 5, 14, 6, 4)
    assert run.in_replica == (0, 0, 1, 1, 1, 0, 1, 0)
    assert run.per_replica == (4, 4)
    assert run.busy_ns == (18, 24)


def test_random_sends_each_request_to_its_seeded_choice():
    run = run_speeds(ARRIVALS, SERVICES, (1, 2, 4), "random", seed=11)

    assert run.assigned == tuple(choice(11, index, 0, 3) for index in range(8))
    assert run.work == tuple(
        service * (1, 2, 4)[replica] for service, replica in zip(SERVICES, run.assigned)
    )


def test_weighted_random_maps_one_draw_over_the_weights():
    # The weights of the fleet (1, 2) are (2, 1): draws 0 and 1 give replica
    # 0, and draw 2 gives replica 1.
    run = run_speeds(ARRIVALS, SERVICES, (1, 2), "weighted-random", seed=7)

    assert run.assigned == tuple(
        0 if choice(7, index, 0, 3) < 2 else 1 for index in range(8)
    )


def test_weighted_random_on_equal_replicas_is_random():
    weighted = run_speeds(ARRIVALS, SERVICES, (2, 2, 2), "weighted-random", seed=3)
    plain = run_speeds(ARRIVALS, SERVICES, (2, 2, 2), "random", seed=3)

    assert weighted.assigned == plain.assigned


def test_weighted_random_sends_requests_in_the_ratio_of_the_speeds():
    count = 7000
    arrivals = tuple(range(count))
    services = (1,) * count
    run = run_speeds(arrivals, services, (1, 1, 1, 2), "weighted-random", seed=1)

    # The weights are (2, 2, 2, 1), so the shares are 2/7, 2/7, 2/7 and 1/7.
    for share, expected in zip(run.per_replica, (2000, 2000, 2000, 1000)):
        assert abs(share - expected) < 120


def test_weighted_round_robin_by_hand():
    # The weights are (2, 1) and W = 3. The current values go (2, 1) -> pick
    # 0 -> (-1, 1); (1, 2) -> pick 1 -> (1, -1); (3, 0) -> pick 0 -> (0, 0),
    # and the cycle starts again.
    run = run_speeds(ARRIVALS, SERVICES, (1, 2), "weighted-round-robin")

    assert run.assigned == (0, 1, 0, 0, 1, 0, 0, 1)


def test_weighted_round_robin_on_equal_replicas_is_round_robin():
    weighted = run_speeds(ARRIVALS, SERVICES, (3, 3, 3), "weighted-round-robin")
    plain = run_speeds(ARRIVALS, SERVICES, (3, 3, 3), "round-robin")

    assert weighted.assigned == plain.assigned


def test_each_cycle_of_weighted_round_robin_follows_the_weights():
    count = 26
    run = run_speeds(
        tuple(range(count)), (1,) * count, (1, 1, 1, 4), "weighted-round-robin"
    )

    # The weights are (4, 4, 4, 1) and W = 13.
    for start in (0, 13):
        cycle = run.assigned[start : start + 13]
        assert [cycle.count(replica) for replica in range(4)] == [4, 4, 4, 1]
    # The slow replica never gets two requests in a row.
    assert all(
        not (first == second == 3)
        for first, second in zip(run.assigned, run.assigned[1:])
    )


def test_shortest_queue_on_a_slow_replica_by_hand():
    # Request 4 finds one request at replica 0 and none at the slow replica
    # 1, so it goes to replica 1 and takes 8 ns there.
    run = run_speeds(ARRIVALS, SERVICES, (1, 2), "shortest-queue")

    assert run.assigned == (0, 1, 0, 1, 1, 0, 0, 0)
    assert run.work == (6, 4, 5, 2, 8, 7, 3, 2)
    assert run.waits == (0, 0, 4, 2, 0, 0, 6, 0)
    assert run.finishes == (6, 5, 11, 7, 18, 18, 21, 32)
    assert run.in_replica == (0, 0, 1, 1, 0, 0, 1, 0)


def test_shortest_expected_delay_on_a_slow_replica_by_hand():
    # Request 1 sees the scores (1 + 1) * 1 and (0 + 1) * 2. The tie goes to
    # replica 0. Request 2 sees 3 and 2, so it goes to the slow replica.
    run = run_speeds(ARRIVALS, SERVICES, (1, 2), "shortest-expected-delay")

    assert run.assigned == (0, 0, 1, 0, 0, 0, 1, 0)
    assert run.work == (6, 2, 10, 1, 4, 7, 6, 2)
    assert run.waits == (0, 5, 0, 5, 0, 3, 0, 0)
    assert run.finishes == (6, 8, 12, 9, 14, 21, 18, 32)
    assert run.in_replica == (0, 1, 0, 2, 0, 1, 0, 0)


def test_shortest_expected_delay_on_equal_replicas_is_shortest_queue():
    arrivals = tuple(range(0, 400, 3))
    services = tuple(5 + (7 * index) % 11 for index in range(len(arrivals)))
    expected = run_speeds(arrivals, services, (2, 2, 2), "shortest-queue")
    run = run_speeds(arrivals, services, (2, 2, 2), "shortest-expected-delay")

    assert run.assigned == expected.assigned
    assert run.finishes == expected.finishes


def test_least_work_on_a_slow_replica_by_hand():
    # Request 2 sees the work left 4 at replica 0 and 3 at replica 1, so it
    # goes to the slow replica and takes 10 ns there. The policy counts the
    # work left, not the work that the new request adds.
    run = run_speeds(ARRIVALS, SERVICES, (1, 2), "least-work")

    assert run.assigned == (0, 1, 1, 0, 0, 0, 1, 0)
    assert run.work == (6, 4, 10, 1, 4, 7, 6, 2)
    assert run.waits == (0, 0, 3, 3, 0, 3, 3, 0)
    assert run.finishes == (6, 5, 15, 7, 14, 21, 21, 32)
    assert run.in_replica == (0, 0, 1, 1, 0, 1, 1, 0)


def test_earliest_finish_on_a_slow_replica_by_hand():
    # Request 2 sees the finish 4 + 5 at replica 0 and 3 + 10 at replica 1,
    # so it stays at the fast replica where least work sends it away.
    run = run_speeds(ARRIVALS, SERVICES, (1, 2), "earliest-finish")

    assert run.assigned == (0, 1, 0, 1, 0, 0, 1, 0)
    assert run.work == (6, 4, 5, 2, 4, 7, 6, 2)
    assert run.waits == (0, 0, 4, 2, 1, 4, 0, 0)
    assert run.finishes == (6, 5, 11, 7, 15, 22, 18, 32)
    assert run.in_replica == (0, 0, 1, 1, 1, 1, 0, 0)


def test_earliest_finish_on_equal_replicas_is_least_work():
    run = run_speeds(ARRIVALS, SERVICES, (1, 1, 1), "earliest-finish")
    same = run_dispatch(ARRIVALS, SERVICES, 3, "least-work")

    assert run.assigned == same.assigned
    assert run.finishes == same.finishes


@pytest.mark.parametrize("policy", POLICIES)
def test_each_policy_keeps_each_replica_in_arrival_order(policy):
    run = run_speeds(ARRIVALS, SERVICES, (1, 2, 3), policy, seed=2)

    for replica in range(3):
        finishes = [
            finish
            for finish, owner in zip(run.finishes, run.assigned)
            if owner == replica
        ]
        assert finishes == sorted(finishes)
    for start, arrival, wait in zip(run.starts, run.arrivals, run.waits):
        assert wait == start - arrival >= 0


def test_a_bad_policy_or_fleet_is_refused():
    with pytest.raises(DispatchError):
        run_speeds(ARRIVALS, SERVICES, (1, 2), "fastest")
    with pytest.raises(DispatchError):
        run_speeds(ARRIVALS, SERVICES, (0, 2), "random")
    with pytest.raises(DispatchError):
        run_speeds(ARRIVALS, SERVICES[:-1], (1, 2), "random")
