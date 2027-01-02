"""The retry policies of the retry storms lab.

A client sends the first try of a request at its arrival. When an attempt
gets no response within the timeout ``tau``, the client abandons it and can
send a retry, up to ``k`` retries for each request. The policies are:

- ``no-retry`` never sends a retry,
- ``immediate`` sends retry ``j`` at the timeout of attempt ``j - 1``,
- ``backoff`` sends retry ``j`` at the timeout plus a full-jitter delay: a
  seeded uniform integer in ``[0, min(cap, base * 2**(j - 1))]``,
- ``budget`` sends the retry at the timeout, as ``immediate`` does, but
  only while the retries sent so far stay within a fixed fraction ``q`` of
  the first tries sent so far: a retry goes out only if ``retries + 1 <= q
  * first_tries``. A refused retry is not sent, and the request fails.

Nothing here imports torch or numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256

from .dispatch_draws import DispatchError

POLICIES = ("no-retry", "immediate", "backoff", "budget")
POLICY_RULES = {
    "no-retry": "the client sends no retry; a request that times out fails",
    "immediate": (
        "the client sends retry j at the timeout of attempt j - 1, for j <= k"
    ),
    "backoff": (
        "the client sends retry j at the timeout of attempt j - 1 plus the "
        "delay u * (c + 1) // 2**64, with c = min(cap, base * 2**(j - 1)) and "
        "u the first 8 bytes of SHA-256(f'{seed}:jitter:{i}:{j}') as a "
        "big-endian integer, for j <= k"
    ),
    "budget": (
        "the client sends retry j at the timeout of attempt j - 1, for j <= k, "
        "only if (retries + 1) <= q * first_tries, with the retries and the "
        "first tries sent before that time; otherwise the request fails"
    ),
}


@dataclass(frozen=True)
class Backoff:
    """The base and the cap of the exponential backoff, in ns."""

    base_ns: int
    cap_ns: int


def checked_backoff(base_ns: object, cap_ns: object) -> Backoff:
    if type(base_ns) is not int or type(cap_ns) is not int:
        raise DispatchError("the backoff base and cap must be integers")
    if not 1 <= base_ns <= cap_ns <= 10**12:
        raise DispatchError("the backoff must satisfy 1 <= base <= cap <= 10**12")
    return Backoff(base_ns, cap_ns)


def jitter_ceiling(backoff: Backoff, retry: int) -> int:
    """The largest delay of retry ``j``: ``min(cap, base * 2**(j - 1))``."""

    if type(retry) is not int or retry < 1:
        raise DispatchError("the retry number must be an integer >= 1")
    return min(backoff.cap_ns, backoff.base_ns * 2 ** (retry - 1))


def backoff_delay(seed: int, request: int, retry: int, backoff: Backoff) -> int:
    """The full-jitter delay of retry ``retry`` of request ``request``."""

    ceiling = jitter_ceiling(backoff, retry)
    digest = sha256(f"{seed}:jitter:{request}:{retry}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") * (ceiling + 1) // 2**64


class RetryBudget:
    """Retries at most the fraction ``q`` of the first tries sent so far."""

    def __init__(self, ratio: Fraction) -> None:
        if type(ratio) is not Fraction or not 0 < ratio <= 1:
            raise DispatchError("the retry budget must be a Fraction in (0, 1]")
        self.ratio = ratio
        self.first_tries = 0
        self.retries = 0

    def first(self) -> None:
        self.first_tries += 1

    def allow(self) -> bool:
        """Take one retry from the budget, if the budget has one."""

        if self.retries + 1 > self.ratio * self.first_tries:
            return False
        self.retries += 1
        return True
