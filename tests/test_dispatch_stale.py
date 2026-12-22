"""Tests of dispatch from a stale board of the replica state."""

from fractions import Fraction

import pytest

from ai_journey.arrivals_draws import arrival_times
from ai_journey.arrivals_queue import run_queue
from ai_journey.dispatch_draws import DispatchError, choice, two_choices
from ai_journey.dispatch_replicas import run_dispatch
from ai_journey.dispatch_stale import STALE_POLICIES, STALE_POLICY_RULES, run_stale
from test_dispatch_central import services

ARRIVALS = (0, 1, 2, 3, 10, 11, 12, 30)
SERVICES = (6, 2, 5, 1, 4, 7, 3, 2)
SLOT = 100


def seeded(replicas, count=600):
    """Slot arrivals near the load 0.8 of each replica, and their services."""

    p = Fraction(replicas, 25)
    return arrival_times(17, count, SLOT, p), services(count)


def test_each_stale_policy_has_a_rule():
    assert set(STALE_POLICY_RULES) == set(STALE_POLICIES)
    assert STALE_POLICIES == (
        "stale-shortest-queue",
        "stale-two-choices",
        "stale-least-work",
        "counted-shortest-queue",
        "counted-two-choices",
    )


def test_a_board_of_10_ns_by_hand():
    run = run_stale(ARRIVALS, SERVICES, 2, "stale-shortest-queue", 10).run

    # The board of time 0 shows two empty replicas, so the first four
    # requests go to replica 0. The board of time 10 shows two requests at
    # replica 0, so the next three go to replica 1.
    assert run.assigned == (0, 0, 0, 0, 1, 1, 1, 0)
    assert run.starts == (0, 6, 8, 13, 10, 14, 21, 30)
    assert run.waits == (0, 5, 6, 10, 0, 3, 9, 0)
    assert run.finishes == (6, 8, 13, 14, 14, 21, 24, 32)
    # The replica counts at each arrival are the true counts, not the board.
    assert run.in_replica == (0, 1, 2, 3, 0, 1, 2, 0)


@pytest.mark.parametrize("replicas", [1, 2, 4, 8])
def test_a_board_that_reads_at_each_slot_is_the_fresh_policy(replicas):
    arrivals, times = seeded(replicas)
    stale = run_stale(arrivals, times, replicas, "stale-shortest-queue", SLOT).run
    fresh = run_dispatch(arrivals, times, replicas, "shortest-queue")

    assert stale.assigned == fresh.assigned
    assert stale.waits == fresh.waits


def test_a_board_that_never_reads_again_sends_each_request_to_replica_0():
    arrivals, times = seeded(4)
    span = arrivals[-1] + 1
    run = run_stale(arrivals, times, 4, "stale-shortest-queue", span).run

    assert set(run.assigned) == {0}
    assert run.waits == run_queue(arrivals, times).waits


@pytest.mark.parametrize("replicas", [1, 2, 4, 8])
def test_two_choices_from_a_board_of_each_slot_is_the_fresh_policy(replicas):
    arrivals, times = seeded(replicas)
    stale = run_stale(arrivals, times, replicas, "stale-two-choices", SLOT, seed=3).run
    fresh = run_dispatch(arrivals, times, replicas, "two-choices", seed=3)

    assert stale.assigned == fresh.assigned
    assert stale.waits == fresh.waits


def test_two_choices_from_a_board_that_never_reads_again_is_random():
    # Each choice shows zero requests, so each request takes its first draw.
    arrivals, times = seeded(4)
    span = arrivals[-1] + 1
    run = run_stale(arrivals, times, 4, "stale-two-choices", span, seed=5).run
    fresh = run_dispatch(arrivals, times, 4, "random", seed=5)

    assert run.assigned == tuple(choice(5, index, 0, 4) for index in range(600))
    assert run.waits == fresh.waits


@pytest.mark.parametrize("replicas", [1, 2, 4, 8])
def test_least_work_from_a_board_of_each_slot_is_the_fresh_policy(replicas):
    arrivals, times = seeded(replicas)
    stale = run_stale(arrivals, times, replicas, "stale-least-work", SLOT).run
    fresh = run_dispatch(arrivals, times, replicas, "least-work")

    assert stale.assigned == fresh.assigned
    assert stale.waits == fresh.waits


def test_least_work_takes_the_least_work_of_the_board_at_the_period_start():
    arrivals, times = seeded(4)
    refresh = 50 * SLOT
    run = run_stale(arrivals, times, 4, "stale-least-work", refresh).run

    for index, replica in enumerate(run.assigned):
        start = arrivals[index] - arrivals[index] % refresh
        work = []
        for other in range(4):
            before = [
                earlier
                for earlier in range(index)
                if run.assigned[earlier] == other and arrivals[earlier] < start
            ]
            free = run.finishes[before[-1]] if before else 0
            work.append(max(0, free - start))
        assert replica == work.index(min(work))


def test_least_work_from_a_board_that_never_reads_again_uses_replica_0():
    arrivals, times = seeded(2)
    run = run_stale(arrivals, times, 2, "stale-least-work", arrivals[-1] + 1).run

    assert set(run.assigned) == {0}


def test_counted_shortest_queue_by_hand():
    run = run_stale(ARRIVALS, SERVICES, 2, "counted-shortest-queue", 10).run

    # The board of time 0 shows two empty replicas, but the balancer counts
    # its own sends, so the first four requests alternate. The board of time
    # 10 shows request 2 at replica 0. Request 6 then counts 1 + 1 requests
    # at replica 0 and 0 + 1 at replica 1.
    assert run.assigned == (0, 1, 0, 1, 1, 0, 1, 0)
    assert run.starts == (0, 1, 6, 3, 10, 11, 14, 30)
    assert run.waits == (0, 0, 4, 0, 0, 0, 2, 0)


@pytest.mark.parametrize("replicas", [1, 2, 4, 8])
def test_counted_shortest_queue_of_each_slot_is_the_fresh_policy(replicas):
    arrivals, times = seeded(replicas)
    stale = run_stale(arrivals, times, replicas, "counted-shortest-queue", SLOT).run
    fresh = run_dispatch(arrivals, times, replicas, "shortest-queue")

    assert stale.assigned == fresh.assigned


@pytest.mark.parametrize("replicas", [2, 4, 8])
def test_counted_shortest_queue_that_never_reads_again_is_round_robin(replicas):
    # With an empty board, the counts are the sends, so the fewest sends go
    # round the replicas in order.
    arrivals, times = seeded(replicas)
    span = arrivals[-1] + 1
    run = run_stale(arrivals, times, replicas, "counted-shortest-queue", span).run
    fresh = run_dispatch(arrivals, times, replicas, "round-robin")

    assert run.assigned == fresh.assigned
    assert run.waits == fresh.waits


@pytest.mark.parametrize("replicas", [1, 2, 4, 8])
def test_counted_two_choices_of_each_slot_is_the_fresh_policy(replicas):
    arrivals, times = seeded(replicas)
    stale = run_stale(
        arrivals, times, replicas, "counted-two-choices", SLOT, seed=7
    ).run
    fresh = run_dispatch(arrivals, times, replicas, "two-choices", seed=7)

    assert stale.assigned == fresh.assigned


def test_counted_two_choices_that_never_reads_again_balances_the_sends():
    # With an empty board, each request takes the choice with fewer sends:
    # two random choices over bins. The counts stay much closer than with
    # one random choice.
    arrivals, times = seeded(8)
    span = arrivals[-1] + 1
    counted = run_stale(arrivals, times, 8, "counted-two-choices", span, seed=2).run
    random = run_dispatch(arrivals, times, 8, "random", seed=2)

    for index, replica in enumerate(counted.assigned):
        first, second = two_choices(2, index, 8)
        sends = [counted.assigned[:index].count(other) for other in (first, second)]
        assert replica == (second if sends[1] < sends[0] else first)
    spread = max(counted.per_replica) - min(counted.per_replica)
    assert spread <= 3 < max(random.per_replica) - min(random.per_replica)


def test_the_largest_herd_of_a_10_ns_board_by_hand():
    stale = run_stale(ARRIVALS, SERVICES, 2, "stale-shortest-queue", 10)
    counted = run_stale(ARRIVALS, SERVICES, 2, "counted-shortest-queue", 10)

    # The stale board sends requests 0 to 3 to replica 0 in the period of 0.
    assert stale.largest_herd == 4
    # The counted board sends two of them to each replica.
    assert counted.largest_herd == 2


@pytest.mark.parametrize("policy", STALE_POLICIES)
def test_a_board_of_each_slot_sends_one_request_in_each_period(policy):
    arrivals, times = seeded(4)

    assert run_stale(arrivals, times, 4, policy, SLOT, seed=1).largest_herd == 1


def test_a_board_that_never_reads_again_herds_every_request():
    arrivals, times = seeded(4)
    span = arrivals[-1] + 1

    assert run_stale(arrivals, times, 4, "stale-shortest-queue", span).largest_herd == (
        600
    )
    counted = run_stale(arrivals, times, 4, "counted-shortest-queue", span)
    assert counted.largest_herd == 150


def test_a_staler_board_waits_longer_here():
    arrivals, times = seeded(4)
    waits = [
        sum(run_stale(arrivals, times, 4, "stale-shortest-queue", refresh).run.waits)
        for refresh in (SLOT, 10 * SLOT, 100 * SLOT, 1000 * SLOT)
    ]

    assert waits == sorted(waits)
    assert waits[-1] > 10 * waits[0]


@pytest.mark.parametrize(
    "replicas,policy,refresh",
    [
        (2, "stale-shortest-queue", 0),
        (2, "stale-shortest-queue", True),
        (2, "stale-shortest-queue", 1.5),
        (2, "shortest-queue", 10),
        (0, "stale-shortest-queue", 10),
    ],
)
def test_bad_stale_inputs_are_refused(replicas, policy, refresh):
    with pytest.raises(DispatchError):
        run_stale(ARRIVALS, SERVICES, replicas, policy, refresh)
