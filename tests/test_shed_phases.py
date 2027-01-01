"""Tests of the early and the late halves of a run."""

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.shed_phases import (
    PHASE_RULE,
    PHASES,
    admitted_block,
    phase_block,
    phase_requests,
)
from ai_journey.shed_replicas import run_shed

OVER = run_shed(list(range(0, 200, 5)), [10] * 40, 1, "admit-all")
BOUNDED = run_shed(list(range(0, 200, 5)), [10] * 40, 1, "bounded-queue", limit=2)


def test_the_rule_splits_the_requests_by_index():
    assert PHASES == ("early", "late")
    assert "i < N // 2" in PHASE_RULE
    assert phase_requests(OVER, "early") == range(20)
    assert phase_requests(OVER, "late") == range(20, 40)
    with pytest.raises(DispatchError, match="phase"):
        phase_requests(OVER, "middle")


def test_the_late_phase_of_admit_all_waits_longer_above_a_load_of_one():
    early = phase_block(OVER, "early", ("50", "99"))
    late = phase_block(OVER, "late", ("50", "99"))

    assert early["phase"] == "early" and early["admitted"] == 20
    assert early["mean_wait_ns"] == "47.5" and late["mean_wait_ns"] == "147.5"
    assert late["percentiles"][-1] == {"percentile": "99", "sojourn_ns": 205}
    assert late["max_sojourn_ns"] == 205


def test_a_bound_keeps_the_two_phases_alike():
    early = phase_block(BOUNDED, "early", ("99",))
    late = phase_block(BOUNDED, "late", ("99",))

    assert early["rejected"] > 0 and late["rejected"] > 0
    assert late["max_sojourn_ns"] <= 20 and early["max_sojourn_ns"] <= 20


def test_a_block_needs_an_admitted_request():
    run = run_shed([0, 0], [10, 10], 1, "global-limit", limit=1)

    assert admitted_block(run, range(1), ("50",))["admitted"] == 1
    with pytest.raises(DispatchError, match="admitted"):
        admitted_block(run, range(1, 2), ("50",))


def test_the_run_block_gives_the_reject_rate_and_the_goodput():
    from ai_journey.shed_phases import GOODPUT_RULE, run_block

    block = run_block(BOUNDED, 20, ("99",))

    assert "good * 10**9 / span" in GOODPUT_RULE
    assert block["requests"] == 40
    assert block["reject_rate"] == f"{block['rejected'] / 40:.4f}"
    assert block["within_slo"] == block["admitted"]
    assert block["span_ns"] == 210 and block["goodput_per_s"] == "100000000.0"


def test_admit_all_above_a_load_of_one_loses_goodput_to_the_slo():
    from ai_journey.shed_phases import run_block

    over = run_block(OVER, 20, ("99",))
    bounded = run_block(BOUNDED, 20, ("99",))

    assert over["reject_rate"] == "0.0000" and over["within_slo"] == 3
    assert float(over["goodput_per_s"]) < float(bounded["goodput_per_s"])
    with pytest.raises(DispatchError, match="SLO"):
        run_block(OVER, 0, ("99",))
