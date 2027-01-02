"""Tests of the replica runs with hedged requests."""

from fractions import Fraction

import pytest

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_draws import DispatchError
from ai_journey.hedge_replicas import HEDGE_RULE, MODE_RULES, MODES, run_hedged
from ai_journey.speeds_replicas import run_speeds

# With the seed 2 and the fleet 1-1, the primary of each request here is
# replica 0, so each copy goes to replica 1.
ARRIVALS = (0, 1, 2)
SERVICES = (10, 10, 10)
COPIES = (3, 3, 3)


def run(**options):
    return run_hedged(ARRIVALS, SERVICES, COPIES, (1, 1), seed=2, **options)


def test_each_mode_has_a_rule():
    assert MODES == tuple(MODE_RULES)
    assert "least work left" in HEDGE_RULE


def test_no_hedge_is_the_weighted_random_policy_of_the_speeds_lab():
    arrivals = arrival_times(1221, 300, 10000, Fraction(3, 10))
    services = tuple(20000 + 997 * (i % 41) for i in range(300))
    for fleet in ((1, 1, 1, 1), (1, 1, 2, 2), (1, 1, 1, 4)):
        found = run_hedged(
            arrivals, services, services, fleet, seed=1221, delay_ns=None
        )
        expected = run_speeds(arrivals, services, fleet, "weighted-random", seed=1221)

        assert found.primary == expected.assigned
        assert found.sojourns == expected.sojourns
        assert found.waits == expected.waits
        assert found.busy_ns == expected.busy_ns
        assert found.hedged == 0 and found.wasted_ns == 0


def test_no_hedge_by_hand():
    found = run(delay_ns=None)

    assert found.primary == (0, 0, 0)
    assert found.sojourns == (10, 19, 28)
    assert found.busy_ns == (30, 0)


def test_no_cancel_by_hand():
    # Each copy takes 3 ns on replica 1 and wins. Each primary runs to its end.
    found = run(delay_ns=4, mode="no-cancel")

    assert found.hedge == (1, 1, 1)
    assert found.winner == (1, 1, 1)
    assert found.sojourns == (7, 9, 11)
    assert found.waits == (4, 6, 8)
    assert found.busy_ns == (30, 9)
    assert found.wasted_ns == 30
    assert found.hedged == 3 and found.copy_wins == 3


def test_cancel_by_hand():
    # Each copy wins and stops its primary in service, so replica 0 starts
    # the next primary at once.
    found = run(delay_ns=4, mode="cancel")

    assert found.winner == (1, 1, 1)
    assert found.sojourns == (7, 9, 11)
    assert found.waits == (4, 6, 8)
    assert found.busy_ns == (13, 9)
    assert found.wasted_ns == 13


def test_cancel_takes_a_queued_copy_out_of_its_queue():
    # Seed 0 and the fleet 1-1-1: the primaries are 1 and 2. Both copies go
    # to replica 0, and the copy of request 1 waits behind the copy of
    # request 0. The primary of request 1 wins at 100, so its copy leaves
    # the queue. The copy of request 0 wins at 201 and stops its primary.
    found = run_hedged(
        (0, 0),
        (300, 100),
        (200, 200),
        (1, 1, 1),
        seed=0,
        delay_ns=1,
        mode="cancel",
    )

    assert found.primary == (1, 2)
    assert found.hedge == (0, 0)
    assert found.winner == (1, 0)
    assert found.sojourns == (201, 100)
    assert found.busy_ns == (200, 201, 100)
    assert found.wasted_ns == 201


def test_a_finish_at_the_hedge_time_stops_the_hedge():
    found = run_hedged((0,), (4,), (1,), (1, 1), seed=2, delay_ns=4)

    assert found.hedge == (None,) and found.sojourns == (4,)


def test_the_copy_goes_to_the_replica_with_the_least_work_left():
    # Seed 0 and the fleet 1-1-1: the primaries are 1, 2, 1, 2.
    found = run_hedged(
        (0, 0, 0, 0),
        (9, 9, 9, 9),
        (1, 1, 1, 1),
        (1, 1, 1),
        seed=0,
        delay_ns=0,
        mode="no-cancel",
    )

    assert found.primary == (1, 2, 1, 2)
    assert found.hedge == (0, 0, 0, 0)
    assert found.sojourns == (1, 2, 3, 4)


@pytest.mark.parametrize(
    "options",
    [
        {"delay_ns": -1},
        {"delay_ns": 1.5},
        {"delay_ns": 1, "mode": "both"},
    ],
)
def test_bad_options_are_refused(options):
    with pytest.raises(DispatchError):
        run(**options)


def test_a_hedge_needs_two_replicas():
    with pytest.raises(DispatchError):
        run_hedged((0,), (1,), (1,), (1,), seed=0, delay_ns=1)
