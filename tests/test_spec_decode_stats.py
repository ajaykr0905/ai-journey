"""The Day 88 statistics follow their rules on hand-made passes and traces."""

from fractions import Fraction

import pytest

from ai_journey.spec_decode_config import SpecDecodeError
from ai_journey.spec_decode_mix import MixRequest
from ai_journey.spec_decode_stats import (
    acceptance,
    ratio,
    request_times,
    side_statistics,
    speedup_parts,
)

REQUESTS = (
    MixRequest(0, "repetitive", (1, 2, 1, 2), 5),
    MixRequest(1, "distinct", (3, 4, 5), 4),
)


def test_each_request_time_follows_the_metric_rule():
    times = request_times(REQUESTS, [(100, 40, 61), (90, 0, 30)])

    assert times == {
        "ttft_ns": [100, 90],
        "tpot_ns": [(40 + 61) // 4, 30 // 3],
        "e2e_ns": [201, 120],
    }


def test_a_side_pools_its_passes_and_sums_each_pass():
    passes = [[(100, 40, 60), (90, 0, 30)], [(110, 50, 70), (80, 10, 20)]]

    row = side_statistics(REQUESTS, passes)

    assert row["timed_passes"] == 2
    assert row["ttft"]["count"] == 4 and row["ttft"]["median_ns"] == 90
    assert [row["pass_decode"]["min_ns"], row["pass_decode"]["max_ns"]] == [130, 150]
    assert [row["pass_e2e"]["min_ns"], row["pass_e2e"]["max_ns"]] == [320, 340]
    assert row["totals"] == {"ttft_ns": 380, "draft_ns": 100, "verify_ns": 180}


def test_acceptance_counts_verify_steps_and_the_histogram_by_kind():
    trace = [((2, 2, 0), (1, 0, 0)), ((2, 1), (0, 1))]

    figures = acceptance(REQUESTS, trace, 2)

    every = figures["all"]
    assert every["steps"] == 5 and every["verify_steps"] == 4
    assert every["drafted_tokens"] == 7 and every["accepted_tokens"] == 2
    assert every["acceptance_rate"] == 2 / 7
    assert every["accepted_per_verify_step"] == 2 / 4
    assert every["mean_acceptance_length"] == 1 + 2 / 4
    assert every["tokens_per_step"] == 7 / 5
    assert every["lookup_hit_share"] == 4 / 5
    assert every["histogram"] == [2, 2, 0]
    assert figures["repetitive"]["histogram"] == [1, 1, 0]
    assert figures["distinct"]["acceptance_rate"] == 1 / 3


def test_a_plain_trace_has_no_rate_and_one_token_per_step():
    trace = [((0,) * 4, (0,) * 4), ((0,) * 3, (0,) * 3)]

    every = acceptance(REQUESTS, trace, 0)["all"]

    assert every["steps"] == 7 and every["verify_steps"] == 0
    assert every["acceptance_rate"] is None
    assert every["mean_acceptance_length"] is None
    assert every["tokens_per_step"] == 1.0
    assert every["histogram"] == [0]


def test_a_trace_that_misses_an_output_token_fails():
    with pytest.raises(SpecDecodeError, match="r000"):
        acceptance(REQUESTS, [((2,), (1,)), ((0,) * 3, (0,) * 3)], 2)
    with pytest.raises(SpecDecodeError, match="each request"):
        acceptance(REQUESTS, [((2,), (1,))], 2)


def test_the_speedup_parts_multiply_back_to_the_pooled_speedup():
    plain_passes = [[(100, 0, 400), (90, 0, 300)], [(100, 0, 420), (90, 0, 280)]]
    side_passes = [[(100, 30, 250), (90, 20, 200)], [(100, 40, 260), (90, 10, 190)]]
    plain = {
        "side": "cpu-plain",
        **side_statistics(REQUESTS, plain_passes),
        "acceptance": acceptance(
            REQUESTS, [((0,) * 4, (0,) * 4), ((0,) * 3, (0,) * 3)], 0
        ),
    }
    side = {
        "side": "cpu-ngram-k2",
        **side_statistics(REQUESTS, side_passes),
        "acceptance": acceptance(REQUESTS, [((2, 2), (1, 1)), ((2, 1), (0, 1))], 2),
    }

    parts = speedup_parts(plain, side, 2)

    plain_ns, side_ns = 1400, 1000
    assert parts["pooled_speedup"] == float(Fraction(plain_ns, side_ns))
    assert parts["tokens_per_step"] == 7 / 4
    assert parts["plain_step_ns"] == plain_ns / 14
    assert parts["draft_cost"] == float(Fraction(100 * 14, 8 * plain_ns))
    assert parts["verify_cost"] == float(Fraction(900 * 14, 8 * plain_ns))
    assert parts["step_cost"] == float(Fraction(1000 * 14, 8 * plain_ns))
    assert parts["speedup"] == ratio(700, 500)
    assert parts["e2e_speedup"] == ratio(700 + 190, 500 + 190)
