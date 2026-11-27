"""Reduce the rank samples of one message size to the nccl-tests numbers.

An all-reduce is done for the group only when the slowest rank has its
result, so each timed iteration takes the maximum of its rank samples.
nccl-tests averages the ranks by default (``-a 1``); ``-a 3`` reports the
maximum, the choice here. The statistics of those maxima are the
nearest-rank quartiles of ``memory_access_benchmark.summarize_timings``:
the median, and the IQR as p75 - p25.

The rates follow the nccl-tests performance page: ``algbw = S / t`` and
``busbw = algbw * 2(n-1)/n``, with ``t`` the median. S bytes over t
nanoseconds is GB/s with 1 GB = 10^9 bytes, the unit of nccl-tests. Each
rate is one correctly rounded division of exact integers, so a verifier
with its own code gets the same bits. The rates at p75 and p25 show the
spread: the slower and the faster quarter of the iterations.

The bus factor makes rates of different world sizes comparable on a ring
of equal links. One CPU has no such links, so a busbw here is a number of
this host, not the speed of an interconnect.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .gloo_config import ELEMENT_BYTES, MAX_WORLD_SIZE, MIN_WORLD_SIZE
from .gloo_config import GlooAllreduceError
from .memory_access_benchmark import TimingSummary, summarize_timings
from .memory_access_pattern import MemoryAccessError
from .serving_analysis import nearest_rank_percentile

RATE_RULE = (
    "algbw_gb_per_second = bytes / median_ns and busbw_gb_per_second = "
    "2 (n - 1) bytes / (n median_ns), each one division of exact integers; "
    "the ranges use p75_ns (slower) and p25_ns (faster) in place of median_ns"
)
MAXIMUM_RULE = (
    "iteration_max_ns[k] = the largest samples_ns[k] over the ranks: the "
    "slowest rank ends the collective for the group"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GlooAllreduceError(message)


def iteration_maxima(rank_samples: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Return the slowest rank's sample of each timed iteration."""

    _require(
        type(rank_samples) in (list, tuple)
        and MIN_WORLD_SIZE <= len(rank_samples) <= MAX_WORLD_SIZE,
        "rank samples must hold one list for each of 2 to 16 ranks",
    )
    lengths = {len(samples) for samples in rank_samples}
    _require(len(lengths) == 1 and 0 not in lengths, "ranks must time equal counts")
    for samples in rank_samples:
        _require(
            all(type(value) is int and value > 0 for value in samples),
            "samples must be positive integer nanoseconds",
        )
    return tuple(max(column) for column in zip(*rank_samples))


def bus_rate(world_size: int, nbytes: int, elapsed_ns: int) -> float:
    """``busbw`` in GB/s: 2 (n - 1) bytes over n times the elapsed nanoseconds."""

    return 2 * (world_size - 1) * nbytes / (world_size * elapsed_ns)


@dataclass(frozen=True)
class SizeStatistics:
    """The nccl-tests numbers of one message size in one world."""

    world_size: int
    nbytes: int
    maxima: tuple[int, ...]
    summary: TimingSummary
    rank_medians: tuple[int, ...]

    @property
    def elements(self) -> int:
        return self.nbytes // ELEMENT_BYTES

    @property
    def algbw(self) -> float:
        return self.nbytes / self.summary.median_ns

    @property
    def busbw(self) -> float:
        return bus_rate(self.world_size, self.nbytes, self.summary.median_ns)

    def to_mapping(self) -> dict[str, object]:
        summary = self.summary
        return {
            "iteration_max_ns": list(self.maxima),
            "timing": summary.to_mapping(),
            "rank_median_ns": list(self.rank_medians),
            "algbw_gb_per_second": self.algbw,
            "busbw_gb_per_second": self.busbw,
            "algbw_range_gb_per_second": [
                self.nbytes / summary.p75_ns,
                self.nbytes / summary.p25_ns,
            ],
            "busbw_range_gb_per_second": [
                bus_rate(self.world_size, self.nbytes, summary.p75_ns),
                bus_rate(self.world_size, self.nbytes, summary.p25_ns),
            ],
        }


def size_statistics(
    world_size: int, nbytes: int, rank_samples: Sequence[Sequence[int]]
) -> SizeStatistics:
    """Reduce the samples of every rank at one size."""

    _require(
        type(world_size) is int and MIN_WORLD_SIZE <= world_size <= MAX_WORLD_SIZE,
        "world_size must be an integer in [2, 16]",
    )
    _require(
        type(nbytes) is int and nbytes > 0 and nbytes % ELEMENT_BYTES == 0,
        "bytes must be a positive multiple of 4",
    )
    _require(len(rank_samples) == world_size, "one sample list for each rank")
    maxima = iteration_maxima(rank_samples)
    try:
        summary = summarize_timings(maxima)
    except MemoryAccessError as error:
        raise GlooAllreduceError(str(error)) from error
    medians = tuple(
        nearest_rank_percentile(tuple(samples), 50) for samples in rank_samples
    )
    return SizeStatistics(world_size, nbytes, maxima, summary, medians)
