"""Explain the TTFT of each Day 89 side from the prefill work it measured.

``serve_load_stats.side_statistics`` gives the Day 87 metrics of a side: a
request's TTFT is the duration of its admission tick. That tick runs one
prefill for every request that it admits. When other requests ran before
it, the tick also decodes them. So the prefill tokens that the tick
computes should set most of the change in TTFT that reuse brings.

For each device and batch size, the lab fits one line by least squares to
the no-reuse sides of all four workloads. Each timed pass gives one point
for each request: ``x`` is the real prefill tokens of its admission tick,
and ``y`` is its TTFT in nanoseconds. ``prefill_from`` pads each suffix to
the longest suffix of its tick, and ``x`` does not count the pads. At batch
size 1, a tick has no pads and an admission tick has no decode step. So
there the slope is the time of one prefill token, and the intercept holds
the fixed cost of a tick. At larger batch sizes, the intercept also holds
the decode step of a mixed tick. The sums are exact integers, so the fit is
a ratio of integers until its last step.

A reuse side computes fewer prefill tokens. The fit predicts a change of
mean TTFT of ``slope * (x_reuse - x_none)`` from that saving alone. The
measured change minus that prediction is the residual. It holds every cost
that the line leaves out: the pads, the copies of each hit, the tree walks
and the scheduler work that the reuse side adds, the part of the fixed cost
of a tick that the intercept does not hold, the effect of the pass that
runs before the side, and the noise of the host. Nothing here imports
torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from .radix_serve_config import RadixServeError
from .radix_serve_schedule import PassPlan

FIT_RULE = (
    "per device and batch size, ordinary least squares over the no-reuse sides "
    "of all workloads, one point for each request of each timed pass: x = "
    "prefill tokens of the admission tick, y = ttft_ns; exact integer sums, "
    "slope = (n Sxy - Sx Sy) / (n Sxx - Sx^2), intercept = (Sy - slope Sx) / n, "
    "r_squared = (n Sxy - Sx Sy)^2 / ((n Sxx - Sx^2)(n Syy - Sy^2))"
)
EXPLAIN_RULE = (
    "for each reuse side: measured_change = mean ttft - mean ttft of the "
    "no-reuse side of the same device, workload and batch size; "
    "predicted_change = slope * (mean x - mean x of that no-reuse side); "
    "residual = measured_change - predicted_change; means are exact before "
    "the last division"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RadixServeError(message)


def admission_prefill(plan: PassPlan) -> tuple[int, ...]:
    """The prefill tokens of the admission tick of each request of a plan."""

    ticks = plan.tick_prefill_tokens
    return tuple(ticks[tick] for tick in plan.schedule.admitted_tick)


def ttft_points(
    plan: PassPlan, passes: Sequence[Sequence[int]]
) -> list[tuple[int, int]]:
    """``(x, ttft_ns)`` for each request of each timed pass of one side."""

    xs = admission_prefill(plan)
    points = []
    for tick_ns in passes:
        _require(len(tick_ns) == len(plan.schedule.ticks), "one duration for each tick")
        for request, tick in enumerate(plan.schedule.admitted_tick):
            points.append((xs[request], tick_ns[tick]))
    return points


def mean(values: Sequence[int]) -> Fraction:
    _require(bool(values), "a mean needs at least one value")
    return Fraction(sum(values), len(values))


def fit_line(points: Sequence[tuple[int, int]]) -> dict[str, object]:
    """The exact least-squares line of ``y`` on ``x``, as floats at the end."""

    count = len(points)
    sum_x = sum(x for x, _ in points)
    sum_y = sum(y for _, y in points)
    sxx = sum(x * x for x, _ in points)
    sxy = sum(x * y for x, y in points)
    syy = sum(y * y for _, y in points)
    spread_x = count * sxx - sum_x * sum_x
    spread_y = count * syy - sum_y * sum_y
    _require(count >= 2 and spread_x > 0, "the fit needs two distinct x values")
    cross = count * sxy - sum_x * sum_y
    slope = Fraction(cross, spread_x)
    intercept = (sum_y - slope * sum_x) / count
    r_squared = (
        Fraction(cross * cross, spread_x * spread_y) if spread_y > 0 else Fraction(0)
    )
    return {
        "points": count,
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
    }


def fit_mapping(fit: dict[str, object]) -> dict[str, object]:
    return {
        "points": fit["points"],
        "slope_ns_per_token": float(fit["slope"]),
        "intercept_ns": float(fit["intercept"]),
        "r_squared": float(fit["r_squared"]),
    }


def explain(
    fit: dict[str, object],
    baseline: tuple[Fraction, Fraction],
    side: tuple[Fraction, Fraction],
) -> dict[str, float]:
    """Split the change of mean TTFT into its prefill part and the rest.

    Each argument pair is ``(mean x, mean ttft_ns)``: the no-reuse side
    first, then the reuse side.
    """

    measured = side[1] - baseline[1]
    predicted = fit["slope"] * (side[0] - baseline[0])
    return {
        "baseline_prefill_tokens_mean": float(baseline[0]),
        "prefill_tokens_mean": float(side[0]),
        "saved_prefill_tokens_mean": float(baseline[0] - side[0]),
        "baseline_ttft_mean_ns": float(baseline[1]),
        "ttft_mean_ns": float(side[1]),
        "measured_change_ns": float(measured),
        "predicted_change_ns": float(predicted),
        "residual_ns": float(measured - predicted),
    }
