"""The order-statistic interval against a brute-force binomial and known counts."""

from fractions import Fraction
from math import comb

import pytest

from ai_journey.latency_tails_interval import (
    LatencyTailsError,
    binomial_cdf,
    coverage_level,
    interval,
    min_samples_for_interval,
    rank_interval,
)


def brute_probability(count, chance, low, high):
    """P(low <= B < high) by direct summation."""

    return sum(
        comb(count, k) * chance**k * (1 - chance) ** (count - k)
        for k in range(low, high)
    )


def test_the_binomial_cdf_sums_to_one():
    cdf = binomial_cdf(30, Fraction(9, 10))

    assert cdf[-1] == 1
    assert all(a <= b for a, b in zip(cdf, cdf[1:]))


@pytest.mark.parametrize(("count", "p"), ((20, 50), (100, 90), (200, 95), (500, 99)))
def test_the_ranks_are_the_equal_tailed_choice(count, p):
    ranks = rank_interval(count, p, "0.95")
    chance = Fraction(p, 100)
    tail = Fraction(1, 40)

    assert ranks.available
    assert brute_probability(count, chance, 0, ranks.lower_rank) <= tail
    assert brute_probability(count, chance, 0, ranks.lower_rank + 1) > tail
    assert brute_probability(count, chance, ranks.upper_rank, count + 1) <= tail
    assert brute_probability(count, chance, ranks.upper_rank - 1, count + 1) > tail
    assert ranks.coverage == brute_probability(
        count, chance, ranks.lower_rank, ranks.upper_rank
    )
    assert ranks.coverage >= Fraction(95, 100)


def test_the_median_of_twenty_samples():
    ranks = rank_interval(20, 50, "0.95")

    assert (ranks.lower_rank, ranks.upper_rank) == (6, 15)
    assert float(ranks.coverage) == pytest.approx(0.958610, abs=1e-6)
    assert interval(list(range(100, 120)), 50, "0.95") == (105, 114)


@pytest.mark.parametrize(
    ("p", "level", "count"),
    ((50, "0.95", 6), (90, "0.95", 36), (95, "0.95", 72), (99, "0.95", 368)),
)
def test_the_smallest_count_with_an_interval(p, level, count):
    assert min_samples_for_interval(p, level) == count
    assert not rank_interval(count - 1, p, level).available
    assert rank_interval(count, p, level).available


def test_twenty_four_samples_have_no_interval_for_p95_or_p99():
    assert interval(list(range(24)), 95, "0.95") is None
    assert interval(list(range(24)), 99, "0.95") is None
    assert interval(list(range(24)), 50, "0.95") is not None


@pytest.mark.parametrize("bad", ("0", "1", "1.5", "x", 0.95, 1))
def test_bad_levels_are_refused(bad):
    with pytest.raises(LatencyTailsError):
        coverage_level(bad)


def test_counts_out_of_range_are_refused():
    with pytest.raises(LatencyTailsError):
        binomial_cdf(0, Fraction(1, 2))
    with pytest.raises(LatencyTailsError):
        binomial_cdf(5001, Fraction(1, 2))
