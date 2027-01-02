"""Tests of the fleet of replicas behind one central FIFO queue."""

import pytest

from ai_journey.dispatch_central import run_central
from ai_journey.dispatch_draws import DispatchError
from fractions import Fraction

from ai_journey.scale_policy import checked_autoscaler, checked_limits
from ai_journey.scale_replicas import FLEET_RULE, SCALE_RULE, ScaleEvent, run_fleet

ARRIVALS = (0, 10, 20, 30, 200)
SERVICES = (50, 50, 50, 50, 10)


def test_the_rule_names_the_order_at_one_time_and_the_cost():
    assert "the finishes go first, then the ends of warm-up" in FLEET_RULE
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


BURST = ((0, 1, 2, 3), (100, 100, 100, 100))
QUEUE = checked_autoscaler("queue-1", "queue", Fraction(1), Fraction(1, 2))
LIMITS = checked_limits(10, 0, 1, 2)


def scaled(arrivals, services, initial, warmup_ns, autoscaler=QUEUE, limits=LIMITS):
    return run_fleet(
        arrivals,
        services,
        0,
        initial,
        warmup_ns=warmup_ns,
        autoscaler=autoscaler,
        limits=limits,
    )


def test_the_scale_rule_names_the_warm_up_and_the_removed_replica():
    assert "ready at start + warmup_ns" in SCALE_RULE
    assert "stops at the finish of its request" in SCALE_RULE
    assert "while a request is still to come or in the system" in SCALE_RULE


def test_a_new_replica_takes_work_only_after_its_warm_up():
    run = scaled(*BURST, 1, 25)

    assert run.events == (ScaleEvent(10, 1, 2),)
    assert run.waits == (0, 34, 98, 132)
    assert run.replica_of == (0, 1, 0, 1)
    # The new replica costs from its start at the check, not from its ready time.
    assert run.spans == ((0, 235), (10, 235))
    assert run.replica_ns == 460
    assert run.max_provisioned == 2


def test_no_warm_up_serves_at_the_check():
    run = scaled(*BURST, 1, 0)

    assert run.waits == (0, 9, 98, 107)
    assert run.end_ns == 210


def test_a_longer_warm_up_never_gives_a_shorter_sojourn_here():
    sums = [sum(scaled(*BURST, 1, warmup).sojourns) for warmup in (0, 25, 80)]

    assert sums == sorted(sums)


def test_an_idle_replica_stops_at_the_check():
    run = scaled((0, 50), (5, 5), 2, 0)

    assert run.events == (ScaleEvent(10, -1, 1),)
    assert run.spans == ((0, 55), (0, 10))
    assert run.replica_of == (0, 0)


def test_a_busy_replica_drains_and_stops_at_its_finish():
    low = checked_autoscaler("queue-low", "queue", Fraction(10), Fraction(3))
    run = scaled((0, 1, 2), (100, 100, 100), 2, 0, autoscaler=low)

    # Replica 1 drains at the first check: it takes no new request, so
    # request 2 waits for replica 0.
    assert run.events == (ScaleEvent(10, -1, 1),)
    assert run.replica_of == (0, 1, 0)
    assert run.spans == ((0, 200), (0, 101))


def test_the_cooldown_spaces_the_scale_events():
    arrivals = tuple(range(0, 300, 3))
    services = (40,) * len(arrivals)
    limits = checked_limits(10, 30, 1, 8)
    run = scaled(arrivals, services, 1, 5, limits=limits)
    times = [event.time_ns for event in run.events]

    assert len(times) >= 3
    assert all(later - earlier >= 30 for earlier, later in zip(times, times[1:]))
    assert run.max_provisioned <= 8


def test_the_checks_stop_when_no_request_is_left():
    run = scaled((0,), (5,), 2, 0)

    assert run.events == ()
    assert run.end_ns == 5


def test_an_autoscaler_needs_its_limits_and_an_initial_fleet_inside_them():
    with pytest.raises(DispatchError):
        run_fleet(*BURST, 0, 1, autoscaler=QUEUE)
    with pytest.raises(DispatchError):
        scaled(*BURST, 3, 0)
    with pytest.raises(DispatchError):
        scaled(*BURST, 1, -1)
