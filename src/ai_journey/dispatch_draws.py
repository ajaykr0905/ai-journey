"""Seeded replica choices for the replica dispatch lab.

A dispatcher that sends each request to a random replica needs one random
draw for each request. This module makes each draw from SHA-256 over the
seed, the request index and the draw index, so that a report can be built
again bit for bit.

A draw takes the first 8 bytes of the digest as a big-endian integer ``u``.
It keeps ``u`` only when ``u`` is below the largest multiple of the replica
count that fits in 64 bits, so ``u mod count`` is exactly uniform. A
refused ``u`` goes to the next attempt. Two choices take two draws and give
two different replicas.

The service sample of each request is a draw of its own stream, with the
word ``service`` in place of ``replica``. Thus the dispatch policy and the
service time do not share a draw. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from hashlib import sha256

CHOICE_RULE = (
    "draw k of request i over n replicas takes u, the first 8 bytes of "
    "SHA-256(f'{seed}:replica:{i}:{k}:{t}') as a big-endian integer, for "
    "t = 0, 1, ...; the first u below 2**64 - 2**64 mod n gives the replica "
    "u mod n; two choices take draw 0 over n and draw 1 over n - 1, and the "
    "second goes up by one when it is not below the first; with one replica, "
    "both choices are replica 0"
)
SAMPLE_RULE = (
    "request i gets the sample u mod m of the m service samples in pass "
    "order, with u the first 8 bytes of SHA-256(f'{seed}:service:{i}:{t}') "
    "as a big-endian integer, for t = 0, 1, ...; the first u below 2**64 - "
    "2**64 mod m counts"
)
MAX_ATTEMPTS = 64
SPACE = 2**64


class DispatchError(ValueError):
    """Raised when a dispatch input or a report is not valid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DispatchError(message)


def _index(value: object, label: str) -> int:
    _require(type(value) is int and value >= 0, f"{label} must be an integer >= 0")
    return value


def _uniform(prefix: str, count: int, label: str) -> int:
    _require(
        type(count) is int and 1 <= count <= SPACE,
        f"the {label} count must be an integer in [1, {SPACE}]",
    )
    limit = SPACE - SPACE % count
    for attempt in range(MAX_ATTEMPTS):
        material = f"{prefix}:{attempt}".encode("ascii")
        value = int.from_bytes(sha256(material).digest()[:8], "big")
        if value < limit:
            return value % count
    raise DispatchError(f"no kept draw in {MAX_ATTEMPTS} attempts")


def choice(seed: int, request: int, draw: int, count: int) -> int:
    """A uniform replica index in ``[0, count)`` from SHA-256 draws."""

    _index(seed, "the seed")
    _index(request, "the request index")
    _index(draw, "the draw index")
    return _uniform(f"{seed}:replica:{request}:{draw}", count, "replica")


def sample_index(seed: int, request: int, count: int) -> int:
    """A uniform service sample index in ``[0, count)`` for one request."""

    _index(seed, "the seed")
    _index(request, "the request index")
    return _uniform(f"{seed}:service:{request}", count, "sample")


def two_choices(seed: int, request: int, count: int) -> tuple[int, int]:
    """Two different replicas, or replica 0 twice when there is one replica."""

    first = choice(seed, request, 0, count)
    if count == 1:
        return first, first
    second = choice(seed, request, 1, count - 1)
    return first, second + 1 if second >= first else second
