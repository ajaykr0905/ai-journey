"""The TTFT fit is exact least squares, and the explanation splits the change."""

from fractions import Fraction

import pytest

from ai_journey.radix_serve_config import RadixServeError
from ai_journey.radix_serve_schedule import plan_pass
from ai_journey.radix_serve_stats import (
    admission_prefill,
    explain,
    fit_line,
    fit_mapping,
    mean,
    ttft_points,
)
from ai_journey.radix_serve_workload import BuiltWorkload, ServedRequest


def workload():
    prompts = [(1, 2, 3, 4), (1, 2, 3, 5), (7, 8)]
    requests = tuple(
        ServedRequest(index, f"r{index}", prompt, 2, None)
        for index, prompt in enumerate(prompts)
    )
    return BuiltWorkload("handmade", requests, ((9, 9), (9, 9), (9, 9)))


def test_a_line_through_every_point_has_its_own_slope_and_intercept():
    points = [(x, 5000 + 300 * x) for x in (1, 4, 4, 9, 20)]

    fit = fit_line(points)

    assert fit["slope"] == 300 and fit["intercept"] == 5000
    assert fit["r_squared"] == 1 and fit["points"] == 5
    assert fit_mapping(fit) == {
        "points": 5,
        "slope_ns_per_token": 300.0,
        "intercept_ns": 5000.0,
        "r_squared": 1.0,
    }


def test_the_fit_keeps_exact_fractions_until_the_end():
    fit = fit_line([(0, 1), (1, 2), (2, 4)])

    assert fit["slope"] == Fraction(3, 2)
    assert fit["intercept"] == Fraction(5, 6)
    assert fit["r_squared"] == Fraction(27, 28)


def test_a_fit_needs_two_distinct_x_values():
    with pytest.raises(RadixServeError, match="two distinct"):
        fit_line([(3, 10), (3, 12)])
    with pytest.raises(RadixServeError, match="two distinct"):
        fit_line([(3, 10)])


def test_the_explanation_splits_the_change_into_prefill_and_the_rest():
    fit = {"slope": Fraction(100), "intercept": Fraction(0)}

    parts = explain(fit, (Fraction(50), Fraction(9000)), (Fraction(10), Fraction(6000)))

    assert parts == {
        "baseline_prefill_tokens_mean": 50.0,
        "prefill_tokens_mean": 10.0,
        "saved_prefill_tokens_mean": 40.0,
        "baseline_ttft_mean_ns": 9000.0,
        "ttft_mean_ns": 6000.0,
        "measured_change_ns": -3000.0,
        "predicted_change_ns": -4000.0,
        "residual_ns": 1000.0,
    }


def test_each_request_takes_the_prefill_of_its_admission_tick():
    plan = plan_pass(workload(), 2, "reuse-fcfs", 16)

    assert plan.schedule.admitted_tick == (0, 0, 2)
    assert plan.tick_prefill_tokens[0] == 8
    assert admission_prefill(plan) == (8, 8, 2)
    points = ttft_points(plan, [(10, 20, 30, 40), (11, 21, 31, 41)])
    assert points == [(8, 10), (8, 10), (2, 30), (8, 11), (8, 11), (2, 31)]
    assert mean([x for x, _ in points]) == 6
    with pytest.raises(RadixServeError, match="one duration"):
        ttft_points(plan, [(10, 20)])
    with pytest.raises(RadixServeError, match="at least one"):
        mean([])
