"""How many samples a later load test needs for each latency tail.

For each percentile and level of the plan grid, the table gives two counts:

- the smallest sample count whose nearest-rank percentile is not just the
  largest sample;
- the smallest sample count that has a distribution-free interval at that
  level.

Below the first count, a reported tail is the maximum. Below the second,
the sample cannot bound the tail without a model of the distribution. The
counts are samples, so a closed-loop test with ``r`` requests in each pass
needs ``ceil(count / r)`` passes. The counts assume independent samples.
"""

from __future__ import annotations

from math import ceil

from .latency_tails_interval import min_samples_for_interval
from .latency_tails_quantiles import min_samples_below_maximum

PLAN_RULE = (
    "below_maximum is the smallest n with ceil(p * n / 100) < n; "
    "with_interval is the smallest n with q**n <= alpha / 2 and "
    "(1 - q)**n <= alpha / 2; passes = ceil(with_interval / requests_per_pass)"
)


def plan_rows(
    percentiles: tuple[str, ...], levels: tuple[str, ...], requests_per_pass: int
) -> list[dict[str, object]]:
    """One row for each percentile and level of the plan grid."""

    rows = []
    for p in percentiles:
        below = min_samples_below_maximum(p)
        for level in levels:
            needed = min_samples_for_interval(p, level)
            rows.append(
                {
                    "percentile": p,
                    "level": level,
                    "below_maximum": below,
                    "with_interval": needed,
                    "passes": ceil(needed / requests_per_pass),
                }
            )
    return rows
