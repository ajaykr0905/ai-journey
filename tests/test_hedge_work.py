"""Tests of the hedge rate and the extra work of a hedged run."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.hedge_replicas import run_hedged
from ai_journey.hedge_work import WORK_RULE, extra_work, work_block

ARRIVALS = (0, 1, 2)
SERVICES = (10, 10, 10)
COPIES = (3, 3, 3)


def run(delay_ns, mode="cancel"):
    return run_hedged(
        ARRIVALS, SERVICES, COPIES, (1, 1), seed=2, delay_ns=delay_ns, mode=mode
    )


def test_the_blocks_by_hand():
    baseline = sum(run(None).busy_ns)

    assert baseline == 30
    assert work_block(run(4, "no-cancel"), baseline) == {
        "hedged": 3,
        "hedge_rate": "1.000",
        "copy_wins": 3,
        "busy_ns": [30, 9],
        "busy_total_ns": 39,
        "wasted_ns": 30,
        "extra_work": "0.3000",
    }
    # With cancel, the fleet does less work than with no hedge.
    assert work_block(run(4), baseline)["extra_work"] == "-0.2667"
    assert extra_work(run(4), baseline) == Fraction(22, 30) - 1
    assert work_block(run(None), baseline)["extra_work"] == "0.0000"
    assert "extra_work" in WORK_RULE


def test_the_work_that_is_not_wasted_is_the_work_of_the_responses():
    for mode in ("cancel", "no-cancel"):
        found = run(4, mode)
        useful = sum(
            (COPIES if copy else SERVICES)[index]
            for index, copy in enumerate(found.winner)
        )
        assert sum(found.busy_ns) - found.wasted_ns == useful


def test_a_bad_baseline_is_refused():
    with pytest.raises(DispatchError):
        extra_work(run(4), 0)
