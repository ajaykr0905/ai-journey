"""nccl-tests bandwidth metrics of an all-reduce: algbw and busbw.

nccl-tests computes both in ``AllReduceGetBw`` (``src/all_reduce.cu``, master
at 826b3e67, read on 2026-11-27): algbw = S / t and busbw = algbw x
2(n - 1)/n, with S in bytes and 1 GB = 10**9 bytes.

The factor 2(n - 1)/n is the share of the buffer that one rank sends in the
ring of ``collective_ring``. Rank r sends 2(n - 1) chunks of S/n bytes, and
``ring_send_factor`` reads that share off the simulator's own byte counts. A
ring whose ranks all send at the link rate B takes t = 2(n - 1)/n x S / B, so
busbw = algbw x 2(n - 1)/n gives back B. Thus busbw compares a run with the
link rate, whatever n is.

nccl-tests applies the same factor whatever algorithm NCCL picked. For a tree
run, busbw is the link rate that a ring would need to finish in the same
time. It is not a count of the bytes that the tree moved.
"""

from __future__ import annotations

from fractions import Fraction

from .collective_cost import MAX_MODEL_RANKS
from .collective_schedule import MAX_ELEMENTS, CollectiveError, Schedule, require_int

GIGA = 10**9
NCCL_TESTS_SOURCE = (
    "https://raw.githubusercontent.com/NVIDIA/nccl-tests/"
    "826b3e67e00e479cba37196806a5e310bf1adb20/src/all_reduce.cu"
)


def _seconds(value: object) -> Fraction:
    if type(value) is not Fraction or value <= 0:
        raise CollectiveError("seconds must be a positive Fraction")
    return value


def algbw(message_bytes: int, seconds: Fraction) -> Fraction:
    """Return S / t in bytes per second."""

    require_int(message_bytes, "message_bytes", 1, MAX_ELEMENTS * 16)
    return message_bytes / _seconds(seconds)


def busbw_factor(ranks: int) -> Fraction:
    """Return 2(n - 1)/n, the all-reduce factor of nccl-tests."""

    require_int(ranks, "ranks", 2, MAX_MODEL_RANKS)
    return Fraction(2 * (ranks - 1), ranks)


def busbw(message_bytes: int, seconds: Fraction, ranks: int) -> Fraction:
    """Return algbw x 2(n - 1)/n in bytes per second."""

    return algbw(message_bytes, seconds) * busbw_factor(ranks)


def ring_send_factor(schedule: Schedule) -> Fraction:
    """Return the most bytes that one rank sends, over S, in a ring schedule."""

    if type(schedule) is not Schedule or schedule.algorithm != "ring":
        raise CollectiveError("the send factor reads a ring Schedule")
    return Fraction(schedule.counts().max_rank_sent_bytes, schedule.message_bytes)


def gigabytes(bytes_per_second: Fraction) -> Fraction:
    """Return a rate in GB/s, with 1 GB = 10**9 bytes as nccl-tests uses."""

    if type(bytes_per_second) is not Fraction or bytes_per_second <= 0:
        raise CollectiveError("a rate must be a positive Fraction")
    return bytes_per_second / GIGA
