from fractions import Fraction

import pytest

from ai_journey.gloo_config import GlooAllreduceError
from ai_journey.gloo_stats import bus_rate, iteration_maxima, size_statistics


def test_each_iteration_takes_the_slowest_rank():
    assert iteration_maxima([[10, 50, 30, 20], [40, 10, 60, 5]]) == (40, 50, 60, 20)
    assert iteration_maxima(((3, 3), (1, 9), (2, 2))) == (3, 9)


def test_the_statistics_use_nearest_rank_quartiles_of_the_maxima():
    statistics = size_statistics(2, 1024, [[10, 50, 30, 20], [40, 10, 60, 5]])
    mapping = statistics.to_mapping()

    # Maxima 40, 50, 60, 20 sort to 20, 40, 50, 60.
    assert mapping["iteration_max_ns"] == [40, 50, 60, 20]
    assert mapping["timing"] == {
        "count": 4,
        "min_ns": 20,
        "p25_ns": 20,
        "median_ns": 40,
        "p75_ns": 50,
        "max_ns": 60,
        "iqr_ns": 30,
    }
    assert mapping["rank_median_ns"] == [20, 10]
    assert mapping["algbw_gb_per_second"] == 1024 / 40
    assert mapping["algbw_range_gb_per_second"] == [1024 / 50, 1024 / 20]


@pytest.mark.parametrize("world_size", [2, 3, 4, 8, 16])
def test_busbw_is_algbw_times_the_declared_bus_factor(world_size):
    nbytes, median = 67108864, 118703017
    samples = [[median, median + 1, median - 1]] * world_size
    statistics = size_statistics(world_size, nbytes, samples)
    exact = Fraction(nbytes, median) * Fraction(2 * (world_size - 1), world_size)

    assert statistics.summary.median_ns == median
    assert statistics.busbw == float(exact) == bus_rate(world_size, nbytes, median)
    if world_size == 2:
        assert statistics.busbw == statistics.algbw


@pytest.mark.parametrize(
    ("world_size", "nbytes", "samples", "message"),
    [
        (2, 1024, [[1, 2], [1]], "equal counts"),
        (2, 1024, [[1, 0], [1, 1]], "positive integer"),
        (2, 1024, [[1, True], [1, 1]], "positive integer"),
        (2, 1024, [[1, 2]], "each rank"),
        (2, 1026, [[1], [1]], "multiple of 4"),
        (1, 1024, [[1]], "world_size"),
    ],
)
def test_broken_samples_are_refused(world_size, nbytes, samples, message):
    with pytest.raises(GlooAllreduceError, match=message):
        size_statistics(world_size, nbytes, samples)
