"""Distribution-free confidence intervals for a latency percentile.

For ``n`` independent samples and a true quantile ``q``, the number ``B``
of samples below that quantile is binomial with ``n`` trials and chance
``q``. So the interval from the ``l``-th to the ``u``-th smallest sample
covers the quantile with a chance of at least ``P(l <= B < u)``. The rule
here is the standard equal-tailed choice:

- ``l`` is the largest rank with ``P(B < l) <= alpha / 2``;
- ``u`` is the smallest rank with ``P(B >= u) <= alpha / 2``.

When ``l < 1`` or ``u > n``, the sample has no such interval: too few
samples sit in that tail. The interval assumes independent samples from one
distribution. Requests that share a batch are not independent, so the
coverage is a statement about the sampling model, not a measured fact.

Every probability is an exact fraction. Nothing here imports numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import comb

from .latency_tails_quantiles import LatencyTailsError, percent, samples

INTERVAL_RULE = (
    "order statistics: with B binomial(n, q), l is the largest rank with "
    "P(B < l) <= alpha / 2 and u is the smallest rank with P(B >= u) <= "
    "alpha / 2; the interval is [sorted[l - 1], sorted[u - 1]] with coverage "
    "P(l <= B < u); exact fractions"
)
MAX_COUNT = 5000


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LatencyTailsError(message)


def coverage_level(value: object) -> Fraction:
    """A confidence level in (0, 1), as an exact fraction from a string."""

    _require(type(value) in (str, Fraction), "a level must be a decimal string")
    try:
        level = Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise LatencyTailsError(f"invalid level {value!r}") from error
    _require(0 < level < 1, "a level must be in (0, 1)")
    return level


def binomial_cdf(count: int, chance: Fraction) -> list[Fraction]:
    """``P(B <= k)`` for k in 0..count, for B binomial(count, chance)."""

    _require(type(count) is int and 0 < count <= MAX_COUNT, "count out of range")
    total = Fraction(0)
    result = []
    for k in range(count + 1):
        total += comb(count, k) * chance**k * (1 - chance) ** (count - k)
        result.append(total)
    return result


@dataclass(frozen=True)
class RankInterval:
    """One-based ranks and the exact coverage, or no interval."""

    count: int
    lower_rank: int | None
    upper_rank: int | None
    coverage: Fraction | None

    @property
    def available(self) -> bool:
        return self.lower_rank is not None


def rank_interval(count: int, p: object, level: object) -> RankInterval:
    """The equal-tailed order-statistic interval of the p-th percentile."""

    chance = percent(p) / 100
    tail = (1 - coverage_level(level)) / 2
    cdf = binomial_cdf(count, chance)
    # P(B < l) = cdf[l - 1] for l >= 1, and 0 for l = 0.
    lower = max(
        (rank for rank in range(1, count + 1) if cdf[rank - 1] <= tail), default=0
    )
    # P(B >= u) = 1 - cdf[u - 1].
    upper = min(
        (rank for rank in range(1, count + 1) if 1 - cdf[rank - 1] <= tail),
        default=count + 1,
    )
    if lower < 1 or upper > count:
        return RankInterval(count, None, None, None)
    return RankInterval(count, lower, upper, cdf[upper - 1] - cdf[lower - 1])


def interval(values: Sequence[int], p: object, level: object) -> tuple[int, int] | None:
    """The interval as two samples, or None when the sample has none."""

    ordered = samples(values)
    ranks = rank_interval(len(ordered), p, level)
    if not ranks.available:
        return None
    return ordered[ranks.lower_rank - 1], ordered[ranks.upper_rank - 1]


def min_samples_for_interval(p: object, level: object) -> int:
    """The smallest sample count that has an interval for the p-th percentile.

    An interval exists when both tails can stay at or below ``alpha / 2``:
    ``P(B >= n) = q**n`` and ``P(B < 1) = (1 - q)**n``. So the count is the
    smallest ``n`` where both powers are at most ``alpha / 2``. This needs no
    binomial table, so it also works for counts above ``MAX_COUNT``.
    """

    chance = percent(p) / 100
    _require(chance < 1, "the p100 has no distribution-free interval")
    tail = (1 - coverage_level(level)) / 2
    count, upper, lower = 1, chance, 1 - chance
    while upper > tail or lower > tail:
        count, upper, lower = count + 1, upper * chance, lower * (1 - chance)
    return count
