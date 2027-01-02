"""Tests of the numbers of a retry run and of its phases."""

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.retry_phases import (
    BLOCK_RULE,
    PHASE_RULE,
    block,
    by_request,
    phase_blocks,
    phase_requests,
    run_block,
)
from ai_journey.retry_pulse import Pulse, pulse_requests
from ai_journey.retry_replicas import run_retry

TIMES = (0, 0)
RUN = run_retry(TIMES, (10, 10), 1, 15, 2, "immediate")


def test_a_run_block_by_hand():
    # Request 0 succeeds at 10. Request 1 times out (finish 20), and its
    # retry at 15 finishes at 30: latency 30. Work 30, wasted 10.
    found = run_block(RUN, TIMES, ("50", "99"))

    assert found == {
        "requests": 2,
        "attempts": 3,
        "retries": 1,
        "amplification": "1.500",
        "successes": 2,
        "success_rate": "1.0000",
        "first_try_successes": 1,
        "busy_ns": 30,
        "wasted_ns": 10,
        "wasted_share": "0.3333",
        "latency_ns": [
            {"percentile": "50", "latency_ns": 10},
            {"percentile": "99", "latency_ns": 30},
        ],
    }
    assert "wasted_share = wasted_ns / busy_ns" in BLOCK_RULE


def test_a_block_with_no_success_has_no_latency():
    run = run_retry((0, 0), (10, 30), 1, 5, 0, "no-retry")

    found = block(by_request(run), (0, 0), [1], ("50",))
    assert found["successes"] == 0 and found["success_rate"] == "0.0000"
    assert found["wasted_share"] == "1.0000"
    assert found["latency_ns"] == [{"percentile": "50", "latency_ns": None}]
    with pytest.raises(DispatchError):
        block(by_request(run), (0, 0), [], ("50",))


def test_the_phases_split_the_requests_by_their_arrival():
    requests = pulse_requests((0, 10, 20, 30), Pulse(1, 2, 3))
    run = run_retry(requests.times, (8,) * 6, 1, 12, 1, "immediate")
    blocks = phase_blocks(run, requests, ("50",))

    assert phase_requests(requests, "pulse") == (1, 2, 3)
    assert [item["phase"] for item in blocks] == ["before", "pulse", "after"]
    assert [item["requests"] for item in blocks] == [1, 3, 2]
    assert sum(item["attempts"] for item in blocks) == len(run.attempts)
    assert blocks[0]["amplification"] == "1.000"
    assert "all its attempts count in that phase" in PHASE_RULE
    with pytest.raises(DispatchError):
        phase_requests(requests, "during")
