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
