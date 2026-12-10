"""Exact percentiles of latency samples, and the sample size a tail needs.

The serving labs of Days 87 to 89 report nearest-rank percentiles:
``sorted(samples)[ceil(p * n / 100) - 1]``. With few samples, a high
percentile of that rule is just the largest sample. For example, with 24
samples the p99 is the maximum and the p95 is the second largest sample.
This module computes the rule with exact fractions and says from which
sample count a percentile stops being the maximum. Exact fractions matter:
in binary floats, 99.9 / 100 * 1000 is a bit above 999, so a float rule
takes sample 1000 of 1000 where the exact rule takes sample 999.

``linear_percentile`` is the interpolation of ``numpy.percentile`` with its
default method, as an exact fraction. It is here only to compare the two
rules. The labs do not use it.

Nothing here imports numpy or torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import ceil

NEAREST_RANK_RULE = (
    "nearest rank: sorted samples[ceil(p * n / 100) - 1], computed with exact "
    "fractions; no interpolation"
)
LINEAR_RULE = (
    "linear: with h = (n - 1) * p / 100, sorted samples[floor(h)] plus "
    "(h - floor(h)) times the gap to the next sample, as an exact fraction"
)


class LatencyTailsError(ValueError):
    """A sample set, a percentile or a report of this lab is not valid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LatencyTailsError(message)


def percent(value: object) -> Fraction:
    """A percentile in (0, 100] as an exact fraction, from an int or a string."""

    _require(
        type(value) in (int, str, Fraction),
        "a percentile must be an int, a decimal string or a fraction",
    )
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise LatencyTailsError(f"invalid percentile {value!r}") from error
    _require(0 < result <= 100, "a percentile must be in (0, 100]")
    return result


def samples(values: Sequence[int]) -> tuple[int, ...]:
    """The samples sorted, after a check that each one is a nonnegative int."""

    _require(
        not isinstance(values, (str, bytes)) and len(values) > 0,
        "a percentile needs at least one sample",
    )
    _require(
        all(type(value) is int and value >= 0 for value in values),
        "samples must be nonnegative integer nanoseconds",
    )
    return tuple(sorted(values))


def nearest_rank_index(count: int, p: object) -> int:
    """The zero-based index of the nearest-rank percentile in a sorted sample."""

    _require(type(count) is int and count > 0, "count must be a positive int")
    return ceil(percent(p) * count / 100) - 1


def nearest_rank(values: Sequence[int], p: object) -> int:
    """The nearest-rank percentile of the samples."""

    ordered = samples(values)
    return ordered[nearest_rank_index(len(ordered), p)]


def linear_percentile(values: Sequence[int], p: object) -> Fraction:
    """The linear interpolation percentile of the samples, as a fraction."""

    ordered = samples(values)
    position = (len(ordered) - 1) * percent(p) / 100
    low = int(position)
    if low == len(ordered) - 1:
        return Fraction(ordered[low])
    return ordered[low] + (position - low) * (ordered[low + 1] - ordered[low])


def is_maximum(count: int, p: object) -> bool:
    """True when the nearest-rank percentile of ``count`` samples is the maximum."""

    return nearest_rank_index(count, p) == count - 1


def min_samples_below_maximum(p: object) -> int:
    """The smallest sample count whose nearest-rank percentile is not the maximum.

    ``ceil(p * n / 100) < n`` holds when ``n >= 100 / (100 - p)``. A p100
    is always the maximum, so it has no such count.
    """

    value = percent(p)
    _require(value < 100, "the p100 is always the maximum")
    count = ceil(100 / (100 - value))
    while is_maximum(count, value):
        count += 1
    return count
