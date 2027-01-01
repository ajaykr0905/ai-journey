"""Tests of the central queue with two classes of the priority classes lab."""

from fractions import Fraction

import pytest

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_central import run_central
from ai_journey.dispatch_draws import DispatchError
from ai_journey.priority_classes import BATCH, INTERACTIVE, request_classes
from ai_journey.priority_queue import FIFO, STRICT, WEIGHTED, label, run_priority

SEED = 1221
INT, B = INTERACTIVE, BATCH


def traffic(count=600, p=Fraction(1, 3)):
    arrivals = arrival_times(SEED, count, 1000, p)
    services = tuple(2000 + (index * 7919) % 9000 for index in range(count))
    return arrivals, services


def test_fifo_is_the_central_fcfs_queue_of_the_dispatch_lab():
    arrivals, services = traffic()
    classes = request_classes(SEED, len(arrivals), 50)

    run = run_priority(arrivals, services, classes, 4, FIFO)
    central = run_central(arrivals, services, 4)

    assert run.starts == central.starts
    assert run.waits == central.waits
    assert run.sojourns == central.sojourns
    assert sum(run.waits) > 0


def test_a_free_replica_takes_a_request_at_its_arrival():
    run = run_priority([0, 1, 2], [10, 10, 10], [B, INT, B], 4, FIFO)

    assert run.waits == (0, 0, 0)
    assert run.sojourns == (10, 10, 10)


def test_no_replica_is_idle_while_a_request_waits():
    arrivals, services = traffic(300, Fraction(1, 2))
    run = run_priority(arrivals, services, request_classes(SEED, 300, 20), 2, FIFO)

    finishes = sorted(start + service for start, service in zip(run.starts, services))
    for start, arrival in zip(run.starts, arrivals):
        if start > arrival:
            assert start in finishes


def test_the_indices_of_a_class_keep_the_arrival_order():
    run = run_priority([0, 1, 2, 3], [5, 5, 5, 5], [INT, B, INT, B], 1, FIFO)

    assert run.of_class(INT) == (0, 2)
    assert run.of_class(B) == (1, 3)
    assert run.starts == (0, 5, 10, 15)


def test_bad_inputs_are_refused():
    with pytest.raises(DispatchError, match="class"):
        run_priority([0, 1], [5, 5], [INT], 1, FIFO)
    with pytest.raises(DispatchError, match="class"):
        run_priority([0, 1], [5, 5], [INT, "bulk"], 1, FIFO)
    with pytest.raises(DispatchError, match="policy"):
        run_priority([0, 1], [5, 5], [INT, B], 1, "lifo")


def test_strict_serves_a_waiting_interactive_request_before_an_earlier_batch():
    run = run_priority([0, 1, 2, 3], [10, 10, 10, 10], [B, B, INT, INT], 1, STRICT)

    assert run.starts == (0, 30, 10, 20)
    assert run.waits == (0, 29, 8, 17)


def test_strict_does_not_preempt_a_batch_request_in_service():
    run = run_priority([0, 1], [100, 10], [B, INT], 1, STRICT)

    assert run.starts == (0, 100)


def test_strict_gives_the_interactive_class_a_lower_mean_wait_than_fifo():
    arrivals, services = traffic(800, Fraction(1, 2))
    classes = request_classes(SEED, 800, 50)
    fifo = run_priority(arrivals, services, classes, 2, FIFO)
    strict = run_priority(arrivals, services, classes, 2, STRICT)

    def mean(run, name):
        return Fraction(
            sum(run.waits[i] for i in run.of_class(name)), len(run.of_class(name))
        )

    assert mean(strict, INT) < mean(fifo, INT)
    assert mean(strict, B) > mean(fifo, B)
    assert max(strict.waits[i] for i in strict.of_class(B)) > max(
        fifo.waits[i] for i in fifo.of_class(B)
    )


def test_weighted_takes_one_batch_start_of_each_w_plus_one_when_both_wait():
    count = 13
    classes = [B] * 4 + [INT] * 9
    run = run_priority([0] * count, [10] * count, classes, 1, WEIGHTED, weight=2)

    order = [classes[i] for i in sorted(range(count), key=lambda i: run.starts[i])]
    assert order[:9] == [INT, B, INT, INT, B, INT, INT, B, INT]
    assert run.policy == WEIGHTED and run.weight == 2
    assert label(WEIGHTED, 2) == "weighted-2"
    assert label(STRICT) == STRICT


def test_weighted_takes_the_only_class_that_waits():
    run = run_priority([0, 0, 0], [10, 10, 10], [INT, INT, INT], 1, WEIGHTED, weight=1)

    assert run.starts == (0, 10, 20)


def test_the_weight_bounds_the_longest_batch_wait_of_strict():
    arrivals, services = traffic(1200, Fraction(3, 5))
    classes = request_classes(SEED, 1200, 80)
    strict = run_priority(arrivals, services, classes, 2, STRICT)
    weighted = run_priority(arrivals, services, classes, 2, WEIGHTED, weight=2)

    def longest(run):
        return max(run.waits[i] for i in run.of_class(B))

    assert longest(weighted) < longest(strict)


@pytest.mark.parametrize(
    ("policy", "weight"),
    [(WEIGHTED, None), (WEIGHTED, 0), (WEIGHTED, 2.0), (WEIGHTED, True), (FIFO, 2)],
)
def test_a_bad_weight_is_refused(policy, weight):
    with pytest.raises(DispatchError, match="weight"):
        run_priority([0, 1], [5, 5], [INT, B], 1, policy, weight=weight)
