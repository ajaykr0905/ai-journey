"""Tests of the central FIFO queue with several servers."""

from fractions import Fraction
from hashlib import sha256

import pytest

from ai_journey.arrivals_draws import arrival_times
from ai_journey.arrivals_queue import run_queue
from ai_journey.dispatch_central import run_central
from ai_journey.dispatch_draws import DispatchError
from ai_journey.dispatch_replicas import run_dispatch

ARRIVALS = (0, 1, 2, 3, 10, 11, 12, 30)
SERVICES = (6, 2, 5, 1, 4, 7, 3, 2)


def services(count):
    """Seeded service times from 1 to 4000 ns."""

    return tuple(
        1
        + int.from_bytes(sha256(f"service:{index}".encode()).digest()[:4], "big") % 4000
        for index in range(count)
    )


def test_two_servers_by_hand():
    # Request 2 takes the server that frees at 3. Request 3 takes the one that
    # frees at 6.
    run = run_central(ARRIVALS, SERVICES, 2)

    assert run.starts == (0, 1, 3, 6, 10, 11, 14, 30)
    assert run.waits == (0, 0, 1, 3, 0, 0, 2, 0)
    assert run.finishes == (6, 3, 8, 7, 14, 18, 17, 32)
    assert run.sojourns == (6, 2, 6, 4, 4, 7, 5, 2)
    assert run.in_system == (0, 1, 2, 2, 0, 1, 2, 0)


def test_one_server_is_the_queue_of_the_arrivals_lab():
    run = run_central(ARRIVALS, SERVICES, 1)
    queue = run_queue(ARRIVALS, SERVICES)

    assert (run.starts, run.waits, run.finishes) == (
        queue.starts,
        queue.waits,
        queue.finishes,
    )
    assert run.in_system == queue.in_system


@pytest.mark.parametrize("servers", [1, 2, 3, 5, 8])
def test_the_least_work_policy_gives_the_waits_of_the_central_queue(servers):
    # The central queue serves in arrival order on the server that frees
    # first. That server holds the least work, so each wait is the same.
    # The mean service time is near 2000 ns, so this is a load near 0.8.
    p = Fraction(servers, 25)
    arrivals = arrival_times(17, 600, 100, p)
    times = services(600)
    central = run_central(arrivals, times, servers)
    dispatched = run_dispatch(arrivals, times, servers, "least-work")

    assert central.waits == dispatched.waits
    assert sorted(central.finishes) == sorted(dispatched.finishes)
    assert sum(central.waits) > 0


def test_enough_servers_mean_no_wait():
    run = run_central(ARRIVALS, SERVICES, len(ARRIVALS))

    assert run.waits == (0,) * len(ARRIVALS)
    assert run.sojourns == SERVICES


@pytest.mark.parametrize(
    "arrivals,times,servers",
    [
        ([], [], 2),
        ([0, 1], [1], 2),
        ([1, 0], [1, 1], 2),
        ([0, 1], [1, 0], 2),
        ([0, 1], [1, 1], 0),
        ([0, 1], [1, 1], 65),
        ([0, 1], [1, 1], 2.0),
    ],
)
def test_bad_central_inputs_are_refused(arrivals, times, servers):
    with pytest.raises(DispatchError):
        run_central(arrivals, times, servers)
