"""Tests of the steps of a run of the autoscaling lab."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.scale_phases import (
    PHASE_RULE,
    requests_in,
    span_overlap,
    step_blocks,
)
from ai_journey.scale_replicas import run_fleet
from ai_journey.scale_schedule import Step

ARRIVALS = (0, 10, 20, 30, 200)
SERVICES = (50, 50, 50, 50, 10)
STEPS = (Step(15, Fraction(1)), Step(100, Fraction(3)), Step(100, Fraction(1)))
RUN = run_fleet(ARRIVALS, SERVICES, 215, 2)


def test_the_rule_names_the_span_of_a_step():
    assert "start[k] <= a[i] < start[k] + duration[k]" in PHASE_RULE
    assert "overlap of each replica span" in PHASE_RULE


def test_each_request_falls_in_one_step():
    assert requests_in(ARRIVALS, 0, 15) == (0, 1)
    assert requests_in(ARRIVALS, 15, 115) == (2, 3)
    assert requests_in(ARRIVALS, 115, 215) == (4,)


def test_the_overlap_cuts_each_span_to_the_step():
    assert span_overlap(((0, 50), (20, 300)), 10, 100) == 40 + 80
    assert span_overlap(((0, 5),), 10, 100) == 0


def test_a_block_gives_the_numbers_of_each_step():
    blocks = step_blocks(RUN, ARRIVALS, STEPS, ("50", "99"))

    assert [block["step"] for block in blocks] == [0, 1, 2]
    assert [block["offered"] for block in blocks] == ["1/1", "3/1", "1/1"]
    assert [block["requests"] for block in blocks] == [2, 2, 1]
    assert blocks[1]["mean_wait_ns"] == "30.0"
    assert blocks[1]["percentiles"][-1]["sojourn_ns"] == 80
    assert sum(block["replica_ns"] for block in blocks) == RUN.replica_ns


def test_a_step_with_no_request_is_refused():
    steps = (Step(15, Fraction(1)), Step(100, Fraction(3)), Step(50, Fraction(1)))

    with pytest.raises(DispatchError, match="step 2"):
        step_blocks(RUN, ARRIVALS, steps, ("99",))
