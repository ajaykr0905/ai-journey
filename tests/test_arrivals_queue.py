"""Tests of the one-server FIFO queue."""

import pytest

from ai_journey.arrivals_draws import ArrivalsError
from ai_journey.arrivals_queue import cycle, run_queue


def test_a_worked_example_by_hand():
    # Request 1 waits 3 ns for request 0. Request 2 arrives to an idle server.
    run = run_queue([0, 2, 20, 21], [5, 4, 1, 3])

    assert run.starts == (0, 5, 20, 21)
    assert run.waits == (0, 3, 0, 0)
    assert run.finishes == (5, 9, 21, 24)
    assert run.sojourns == (5, 7, 1, 3)
    assert run.in_system == (0, 1, 0, 0)
    assert run.busy_ns == 13
    assert run.span_ns == 24


def test_arrivals_at_one_time_queue_behind_each_other():
    run = run_queue([0, 0, 0], [10, 10, 10])

    assert run.waits == (0, 10, 20)
    assert run.in_system == (0, 1, 2)


def test_spaced_arrivals_never_wait_as_in_a_closed_loop():
    services = (7, 3, 9, 4)
    arrivals = (0, 10, 20, 30)
    run = run_queue(arrivals, services)

    assert run.waits == (0, 0, 0, 0)
    assert run.sojourns == services


def test_cycle_repeats_the_samples_in_order():
    assert cycle([1, 2, 3], 7) == (1, 2, 3, 1, 2, 3, 1)


@pytest.mark.parametrize(
    "arrivals,services",
    [
        ([], []),
        ([0, 1], [1]),
        ([1, 0], [1, 1]),
        ([0, 1], [1, 0]),
        ([0, -1], [1, 1]),
        ([0, 1.5], [1, 1]),
        ("01", [1, 1]),
    ],
)
def test_bad_queue_inputs_are_refused(arrivals, services):
    with pytest.raises(ArrivalsError):
        run_queue(arrivals, services)
