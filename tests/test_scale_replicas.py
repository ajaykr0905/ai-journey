"""Tests of the fleet of replicas behind one central FIFO queue."""

import pytest

from ai_journey.dispatch_central import run_central
from ai_journey.dispatch_draws import DispatchError
from ai_journey.scale_replicas import FLEET_RULE, run_fleet

ARRIVALS = (0, 10, 20, 30, 200)
SERVICES = (50, 50, 50, 50, 10)


def test_the_rule_names_the_order_at_one_time_and_the_cost():
    assert "the finishes go first, then the arrivals" in FLEET_RULE
    assert "the lowest index first" in FLEET_RULE
    assert "stop - start in ns" in FLEET_RULE


def test_two_replicas_serve_in_arrival_order():
    run = run_fleet(ARRIVALS, SERVICES, 100, 2)

    assert run.waits == (0, 0, 30, 30, 0)
    assert run.sojourns == (50, 50, 80, 80, 10)
    assert run.replica_of == (0, 1, 0, 1, 0)
    assert run.end_ns == 210
    assert run.spans == ((0, 210), (0, 210))
    assert run.replica_ns == 420


def test_the_end_of_the_schedule_can_come_after_the_last_finish():
    run = run_fleet(ARRIVALS, SERVICES, 1000, 3)

    assert run.end_ns == 1000
    assert run.replica_ns == 3000


def test_a_static_fleet_gives_the_waits_of_the_central_queue():
    arrivals = tuple(range(0, 4000, 7))
    services = tuple(5 + (index * 37) % 41 for index in range(len(arrivals)))

    for replicas in (1, 2, 5):
        run = run_fleet(arrivals, services, 0, replicas)
        assert run.waits == run_central(arrivals, services, replicas).waits


@pytest.mark.parametrize(
    "arguments",
    [
        (ARRIVALS, SERVICES, 0, 0),
        (ARRIVALS, SERVICES, 0, 65),
        (ARRIVALS, SERVICES, -1, 1),
        (ARRIVALS, SERVICES[:-1], 0, 1),
    ],
)
def test_bad_inputs_are_refused(arguments):
    with pytest.raises(DispatchError):
        run_fleet(*arguments)
