"""Tests of the replica queues and their dispatch policies."""

import pytest

from ai_journey.arrivals_queue import run_queue
from ai_journey.dispatch_draws import DispatchError, choice
from ai_journey.dispatch_replicas import POLICIES, POLICY_RULES, run_dispatch

ARRIVALS = (0, 1, 2, 3, 10, 11, 12, 30)
SERVICES = (6, 2, 5, 1, 4, 7, 3, 2)


def test_each_policy_has_a_rule():
    assert set(POLICY_RULES) == set(POLICIES)
    assert POLICIES[:2] == ("random", "round-robin")


@pytest.mark.parametrize("policy", POLICIES)
def test_one_replica_is_the_one_server_queue_of_the_arrivals_lab(policy):
    run = run_dispatch(ARRIVALS, SERVICES, 1, policy, seed=4)
    queue = run_queue(ARRIVALS, SERVICES)

    assert run.assigned == (0,) * len(ARRIVALS)
    assert run.starts == queue.starts
    assert run.waits == queue.waits
    assert run.finishes == queue.finishes
    assert run.sojourns == queue.sojourns
    assert run.in_replica == queue.in_system


def test_round_robin_by_hand():
    # Replica 0 gets requests 0, 2, 4, 6. Replica 1 gets requests 1, 3, 5, 7.
    run = run_dispatch(ARRIVALS, SERVICES, 2, "round-robin")

    assert run.assigned == (0, 1, 0, 1, 0, 1, 0, 1)
    assert run.starts == (0, 1, 6, 3, 11, 11, 15, 30)
    assert run.waits == (0, 0, 4, 0, 1, 0, 3, 0)
    assert run.finishes == (6, 3, 11, 4, 15, 18, 18, 32)
    assert run.sojourns == (6, 2, 9, 1, 5, 7, 6, 2)
    # Request 2 finds request 0 at replica 0. Request 6 finds request 4.
    assert run.in_replica == (0, 0, 1, 0, 1, 0, 1, 0)
    assert run.per_replica == (4, 4)
    assert run.busy_ns == (18, 12)


def test_random_sends_each_request_to_its_seeded_choice():
    run = run_dispatch(ARRIVALS, SERVICES, 3, "random", seed=11)

    assert run.assigned == tuple(choice(11, index, 0, 3) for index in range(8))


@pytest.mark.parametrize("policy", ["random", "round-robin"])
def test_a_blind_policy_does_not_look_at_the_service_times(policy):
    one = run_dispatch(ARRIVALS, SERVICES, 3, policy, seed=2)
    other = run_dispatch(ARRIVALS, tuple(reversed(SERVICES)), 3, policy, seed=2)

    assert one.assigned == other.assigned


@pytest.mark.parametrize("policy", POLICIES)
def test_each_replica_serves_its_requests_in_arrival_order(policy):
    run = run_dispatch(ARRIVALS, SERVICES, 3, policy, seed=8)

    for replica in range(3):
        mine = [index for index, value in enumerate(run.assigned) if value == replica]
        for earlier, later in zip(mine, mine[1:]):
            assert run.starts[later] == max(ARRIVALS[later], run.finishes[earlier])
    assert sum(run.per_replica) == len(ARRIVALS)
    assert sum(run.busy_ns) == sum(SERVICES)
    assert all(
        wait + service == sojourn
        for wait, service, sojourn in zip(run.waits, SERVICES, run.sojourns)
    )


@pytest.mark.parametrize(
    "arrivals,services,replicas,policy",
    [
        ([], [], 2, "random"),
        ([0, 1], [1], 2, "random"),
        ([1, 0], [1, 1], 2, "random"),
        ([0, 1], [1, 0], 2, "random"),
        ([0, 1.5], [1, 1], 2, "random"),
        ([0, 1], [1, 1], 0, "random"),
        ([0, 1], [1, 1], True, "random"),
        ([0, 1], [1, 1], 2, "fastest"),
        ("01", [1, 1], 2, "random"),
    ],
)
def test_bad_dispatch_inputs_are_refused(arrivals, services, replicas, policy):
    with pytest.raises(DispatchError):
        run_dispatch(arrivals, services, replicas, policy)
