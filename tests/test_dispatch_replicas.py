"""Tests of the replica queues and their dispatch policies."""

import pytest

from ai_journey.arrivals_queue import run_queue
from ai_journey.dispatch_draws import DispatchError, choice, two_choices
from ai_journey.dispatch_replicas import POLICIES, POLICY_RULES, run_dispatch

ARRIVALS = (0, 1, 2, 3, 10, 11, 12, 30)
SERVICES = (6, 2, 5, 1, 4, 7, 3, 2)


def test_each_policy_has_a_rule():
    assert set(POLICY_RULES) == set(POLICIES)
    assert POLICIES == (
        "random",
        "round-robin",
        "shortest-queue",
        "two-choices",
        "least-work",
    )


def seen(run, index, replica):
    """The requests that request ``index`` finds at ``replica`` when it arrives."""

    return sum(
        1
        for earlier in range(index)
        if run.assigned[earlier] == replica
        and run.finishes[earlier] > run.arrivals[index]
    )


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


def test_shortest_queue_by_hand():
    run = run_dispatch(ARRIVALS, SERVICES, 2, "shortest-queue")

    # Request 2 finds one request at each replica and takes the lower index.
    # Request 6 does too, so it waits behind the long request 5.
    assert run.assigned == (0, 1, 0, 1, 1, 0, 0, 0)
    assert run.starts == (0, 1, 6, 3, 10, 11, 18, 30)
    assert run.waits == (0, 0, 4, 0, 0, 0, 6, 0)
    assert run.finishes == (6, 3, 11, 4, 14, 18, 21, 32)
    assert run.in_replica == (0, 0, 1, 0, 0, 0, 1, 0)


def test_shortest_queue_takes_the_lowest_replica_with_the_fewest_requests():
    run = run_dispatch(sorted(ARRIVALS * 3), SERVICES * 3, 3, "shortest-queue")

    for index, replica in enumerate(run.assigned):
        counts = [seen(run, index, other) for other in range(3)]
        assert replica == counts.index(min(counts))
        assert run.in_replica[index] == counts[replica]


def test_two_choices_takes_the_shorter_of_its_two_draws():
    arrivals = sorted(ARRIVALS * 4)
    run = run_dispatch(arrivals, SERVICES * 4, 4, "two-choices", seed=6)

    for index, replica in enumerate(run.assigned):
        first, second = two_choices(6, index, 4)
        fewer = second if seen(run, index, second) < seen(run, index, first) else first
        assert replica == fewer


def test_two_choices_over_two_replicas_never_takes_the_longer_queue():
    run = run_dispatch(sorted(ARRIVALS * 3), SERVICES * 3, 2, "two-choices", seed=1)

    for index, replica in enumerate(run.assigned):
        assert seen(run, index, replica) <= seen(run, index, 1 - replica)


def test_least_work_by_hand():
    run = run_dispatch(ARRIVALS, SERVICES, 2, "least-work")

    # Request 2 finds 4 ns of work at replica 0 and 1 ns at replica 1.
    # Request 6 finds 2 ns at replica 0 and 6 ns at replica 1, so it does not
    # wait behind the long request 5 as with the shortest queue.
    assert run.assigned == (0, 1, 1, 0, 0, 1, 0, 0)
    assert run.starts == (0, 1, 3, 6, 10, 11, 14, 30)
    assert run.waits == (0, 0, 1, 3, 0, 0, 2, 0)
    assert run.finishes == (6, 3, 8, 7, 14, 18, 17, 32)
    assert run.in_replica == (0, 0, 1, 1, 0, 0, 1, 0)


def test_least_work_takes_the_lowest_replica_that_frees_first():
    arrivals = sorted(ARRIVALS * 3)
    run = run_dispatch(arrivals, SERVICES * 3, 3, "least-work")

    for index, replica in enumerate(run.assigned):
        work = []
        for other in range(3):
            mine = [
                earlier for earlier in range(index) if run.assigned[earlier] == other
            ]
            free = run.finishes[mine[-1]] if mine else 0
            work.append(max(0, free - arrivals[index]))
        assert replica == work.index(min(work))
        assert run.waits[index] == min(work)


def test_least_work_looks_at_the_service_times():
    one = run_dispatch(ARRIVALS, SERVICES, 2, "least-work")
    other = run_dispatch(ARRIVALS, tuple(reversed(SERVICES)), 2, "least-work")

    assert one.assigned != other.assigned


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
