"""Tests of the round-robin fleet and its admission policies."""

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.shed_replicas import POLICIES, SHED_RULE, run_shed


def test_the_rule_names_the_round_robin_and_the_rejection():
    assert "r = i mod n" in SHED_RULE
    assert "a rejected request uses no replica time" in SHED_RULE
    assert POLICIES[0] == "admit-all"


def test_admit_all_keeps_each_request_in_a_fifo_queue():
    run = run_shed([0, 0, 0, 0], [10, 10, 10, 10], 2, "admit-all")

    assert run.assigned == (0, 1, 0, 1)
    assert run.admitted == (True,) * 4
    assert run.held == (0, 0, 1, 1)
    assert run.starts == (0, 0, 10, 10)
    assert run.waits == (0, 0, 10, 10)
    assert run.sojourns == (10, 10, 20, 20)
    assert run.rejected == 0


def test_a_finished_request_leaves_the_queue():
    run = run_shed([0, 10, 25], [10, 10, 10], 1, "admit-all")

    assert run.held == (0, 0, 0)
    assert run.waits == (0, 0, 0)


def test_admit_all_grows_the_wait_above_a_load_of_one():
    run = run_shed(list(range(0, 100, 5)), [10] * 20, 1, "admit-all")

    assert run.waits[-1] == 95
    assert list(run.waits) == sorted(run.waits)


def test_bad_inputs_are_refused():
    with pytest.raises(DispatchError, match="policy"):
        run_shed([0], [1], 1, "drop-all")
    with pytest.raises(DispatchError, match="limit"):
        run_shed([0], [1], 1, "admit-all", limit=2)
    with pytest.raises(DispatchError):
        run_shed([0], [1], 0, "admit-all")


def test_a_bounded_queue_rejects_a_request_at_a_full_replica():
    run = run_shed([0, 1, 2, 3, 30], [10] * 5, 1, "bounded-queue", limit=2)

    assert run.held == (0, 1, 2, 2, 0)
    assert run.admitted == (True, True, False, False, True)
    assert run.finishes == (10, 20, None, None, 40)
    assert run.rejected == 2
    assert run.sojourns == (10, 19, 10)


def test_a_bounded_queue_keeps_each_sojourn_below_the_bound():
    services = [7, 3, 9, 1, 5] * 20
    run = run_shed(list(range(100)), services, 2, "bounded-queue", limit=3)

    assert run.rejected > 0
    assert max(run.sojourns) <= 3 * max(services)
    assert max(held for held, kept in zip(run.held, run.admitted) if kept) < 3


@pytest.mark.parametrize("limit", [None, 0, 1.5, True])
def test_a_bounded_queue_needs_an_integer_bound(limit):
    with pytest.raises(DispatchError, match="limit"):
        run_shed([0], [1], 1, "bounded-queue", limit=limit)


def test_a_global_limit_counts_the_requests_of_the_whole_fleet():
    run = run_shed([0, 0, 0, 0, 0], [10] * 5, 2, "global-limit", limit=3)

    assert run.totals == (0, 1, 2, 3, 3)
    assert run.admitted == (True, True, True, False, False)
    assert run.rejected == 2


def test_a_global_limit_lets_one_replica_hold_more_than_its_share():
    # The odd requests finish at once, so replica 0 holds three requests.
    run = run_shed(
        [0, 0, 1, 2, 3, 4], [50, 1, 50, 1, 50, 1], 2, "global-limit", limit=4
    )

    assert run.admitted == (True,) * 6
    assert run.held[4] == 2 and max(run.totals) <= 3


def test_a_global_limit_needs_an_integer_limit():
    with pytest.raises(DispatchError, match="limit"):
        run_shed([0], [1], 1, "global-limit")


def test_a_wait_limit_rejects_a_request_that_is_expected_to_miss_the_slo():
    from fractions import Fraction

    run = run_shed(
        [0, 1, 2, 3], [10] * 4, 1, "wait-limit", limit=25, mean_service=Fraction(10)
    )

    # The expected waits are 0, 9 and 18; 18 + 10 > 25, so request 2 is out.
    assert run.admitted == (True, True, False, False)
    assert run.sojourns == (10, 19)
    assert max(run.sojourns) <= 25 - 10 + 10


def test_a_wait_limit_needs_a_mean_service_time_and_no_other_policy_takes_one():
    from fractions import Fraction

    with pytest.raises(DispatchError, match="mean_service"):
        run_shed([0], [1], 1, "wait-limit", limit=5)
    with pytest.raises(DispatchError, match="mean service"):
        run_shed([0], [1], 1, "admit-all", mean_service=Fraction(1))
