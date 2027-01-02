"""The two request classes of the priority classes lab.

Each request is ``interactive`` or ``batch``. The class of request ``i``
comes from a seeded draw ``u[i]`` in ``[0, 100)``: request ``i`` is
interactive when ``u[i] < share``, with ``share`` the interactive share in
percent. The draw does not depend on the share, so the interactive requests
of a small share are also interactive at each larger share. The draw is
also independent of the arrival and the service draws, so the service time
of a request does not depend on its class. Nothing here imports torch or
numpy.
"""

from __future__ import annotations

from hashlib import sha256

from .dispatch_draws import DispatchError

INTERACTIVE = "interactive"
BATCH = "batch"
CLASSES = (INTERACTIVE, BATCH)
PERCENT = 100
MAX_ATTEMPTS = 64
SPACE = 2**64
CLASS_RULE = (
    "request i takes u, the first 8 bytes of SHA-256(f'{seed}:class:{i}:{t}') "
    "as a big-endian integer, for t = 0, 1, ...; the first u below 2**64 - "
    "2**64 mod 100 gives u[i] = u mod 100; request i is interactive when "
    "u[i] < share, with share the interactive share in percent, and batch "
    "when it is not"
)


def _index(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise DispatchError(f"{label} must be an integer >= 0")
    return value


def class_draw(seed: int, request: int) -> int:
    """The seeded draw of one request, in ``[0, 100)``."""

    _index(seed, "the seed")
    _index(request, "the request index")
    limit = SPACE - SPACE % PERCENT
    for attempt in range(MAX_ATTEMPTS):
        material = f"{seed}:class:{request}:{attempt}".encode("ascii")
        value = int.from_bytes(sha256(material).digest()[:8], "big")
        if value < limit:
            return value % PERCENT
    raise DispatchError(f"no kept draw in {MAX_ATTEMPTS} attempts")


def checked_share(value: object) -> int:
    """An interactive share in percent, with both classes possible."""

    if type(value) is not int or not 1 <= value <= PERCENT - 1:
        raise DispatchError("the interactive share must be an integer in [1, 99]")
    return value


def request_classes(seed: int, count: int, share: int) -> tuple[str, ...]:
    """The class of each of ``count`` requests at one interactive share."""

    share = checked_share(share)
    if type(count) is not int or count < 1:
        raise DispatchError("the request count must be an integer >= 1")
    return tuple(
        INTERACTIVE if class_draw(seed, request) < share else BATCH
        for request in range(count)
    )
