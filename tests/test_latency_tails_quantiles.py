"""The exact percentile rules against NumPy and against hand-counted cases."""

from fractions import Fraction

import numpy
import pytest

from ai_journey.latency_tails_quantiles import (
    LatencyTailsError,
    is_maximum,
    linear_percentile,
    min_samples_below_maximum,
    nearest_rank,
    nearest_rank_index,
    percent,
)
from ai_journey.serving_analysis import nearest_rank_percentile

PERCENTILES = (1, 25, 50, 75, 90, 95, 99, "99.9", 100)


def draws(seed, count):
    return [
        int(value) for value in numpy.random.default_rng(seed).integers(0, 10**7, count)
    ]


@pytest.mark.parametrize("count", (1, 2, 3, 7, 24, 99, 100, 101, 1000))
def test_nearest_rank_matches_the_inverted_cdf_of_numpy(count):
    values = draws(count, count)
    for p in PERCENTILES[:-2] + (100,):
        expected = numpy.percentile(values, float(Fraction(p)), method="inverted_cdf")
        assert nearest_rank(values, p) == int(expected), (count, p)


@pytest.mark.parametrize("count", (1, 2, 5, 24, 100))
def test_linear_matches_the_default_method_of_numpy(count):
    values = draws(100 + count, count)
    for p in PERCENTILES:
        expected = numpy.percentile(values, float(Fraction(p)))
        assert float(linear_percentile(values, p)) == pytest.approx(expected, rel=1e-12)


def test_nearest_rank_matches_the_day_70_integer_rule():
    values = draws(7, 57)
    for p in (1, 25, 50, 90, 95, 99, 100):
        assert nearest_rank(values, p) == nearest_rank_percentile(tuple(values), p)


def test_twenty_four_samples_give_the_maximum_for_p99_only():
    values = list(range(1, 25))

    assert nearest_rank(values, 90) == 22
    assert nearest_rank(values, 95) == 23
    assert nearest_rank(values, 99) == 24
    assert is_maximum(24, 99) and not is_maximum(24, 95)


def test_numpy_floats_move_the_p999_of_1000_samples_to_the_maximum():
    # 99.9 / 100 * 1000 is 999 exactly. In binary floats it is a bit above 999,
    # so the inverted CDF of NumPy takes sample 1000. The exact rule takes 999.
    values = list(range(1, 1001))

    assert nearest_rank(values, "99.9") == 999
    assert numpy.percentile(values, 99.9, method="inverted_cdf") == 1000


@pytest.mark.parametrize(
    ("p", "count"), ((50, 2), (90, 10), (95, 20), (99, 100), ("99.9", 1000))
)
def test_the_sample_count_where_a_percentile_leaves_the_maximum(p, count):
    assert min_samples_below_maximum(p) == count
    assert is_maximum(count - 1, p) and not is_maximum(count, p)


def test_the_index_uses_exact_fractions():
    # 0.95 * 20 is 19 exactly, but 0.95 * 20 in binary floats is 19.000000000000004.
    assert nearest_rank_index(20, 95) == 18
    assert nearest_rank_index(20, "95") == 18
    assert nearest_rank_index(1000, "99.9") == 998


@pytest.mark.parametrize("bad", (0, -1, 101, "abc", 1.5, True, None, "1/0"))
def test_bad_percentiles_are_refused(bad):
    with pytest.raises(LatencyTailsError):
        percent(bad)


@pytest.mark.parametrize("bad", ([], [1, -1], [1, 2.0], [True], "12"))
def test_bad_samples_are_refused(bad):
    with pytest.raises(LatencyTailsError):
        nearest_rank(bad, 50)


def test_p100_has_no_count_below_the_maximum():
    with pytest.raises(LatencyTailsError):
        min_samples_below_maximum(100)
