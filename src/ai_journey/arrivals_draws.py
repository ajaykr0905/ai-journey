"""Seeded open-loop arrival times from independent Bernoulli slots.

A closed-loop load test sends the next request only when an earlier one
returns, so a slow server also slows the test. An open-loop test sends
requests at times that do not depend on the server. This module draws such
times without floats.

Time is cut into slots of ``slot_ns`` nanoseconds. In each slot, one
request arrives with probability ``p``, and no request arrives otherwise.
Each slot is one SHA-256 draw over the seed and the slot index, so the slots
are independent. The gaps between arrivals are then geometric, the
discrete form of the exponential gaps of a Poisson process. The mean gap is
``slot_ns / p``. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from fractions import Fraction
from hashlib import sha256

DRAW_RULE = (
    "slot s holds an arrival when the first 8 bytes of "
    "SHA-256(f'{seed}:arrival:{s}'), a big-endian integer u, satisfy "
    "u * q < p_numerator * 2**64 for p = p_numerator / q; the arrival time is "
    "s * slot_ns"
)
MAX_SLOTS = 10_000_000


class ArrivalsError(ValueError):
    """Raised when an arrival input or a report is not valid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArrivalsError(message)


def probability(value: object) -> Fraction:
    """A slot probability: a Fraction in (0, 1)."""

    _require(type(value) is Fraction, "the slot probability must be a Fraction")
    _require(0 < value < 1, "the slot probability must be in (0, 1)")
    return value


def slot_has_arrival(seed: int, slot: int, p: Fraction) -> bool:
    """Whether slot ``slot`` holds an arrival, from one SHA-256 draw."""

    material = f"{seed}:arrival:{slot}".encode("ascii")
    value = int.from_bytes(sha256(material).digest()[:8], "big")
    return value * p.denominator < p.numerator * 2**64


def arrival_times(seed: int, count: int, slot_ns: int, p: object) -> tuple[int, ...]:
    """The times in nanoseconds of the first ``count`` arrivals."""

    _require(type(seed) is int and seed >= 0, "the seed must be an integer >= 0")
    _require(type(count) is int and count >= 1, "the count must be an integer >= 1")
    _require(type(slot_ns) is int and slot_ns >= 1, "slot_ns must be an integer >= 1")
    p = probability(p)
    times = []
    slot = 0
    while len(times) < count:
        _require(slot < MAX_SLOTS, f"no {count} arrivals in {MAX_SLOTS} slots")
        if slot_has_arrival(seed, slot, p):
            times.append(slot * slot_ns)
        slot += 1
    return tuple(times)


def gaps(times: tuple[int, ...]) -> tuple[int, ...]:
    """The gaps between consecutive arrivals."""

    return tuple(later - earlier for earlier, later in zip(times, times[1:]))
