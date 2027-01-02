"""A fleet of equal replicas that does not cancel abandoned work.

Each replica is one FIFO server with the recorded service times, as in the
replica dispatch lab. The balancer sends each attempt, a first try or a
retry, at its send time ``t`` to the replica that holds the fewest
attempts, in its queue or in service, with ``finish > t``, and the lowest
index on a tie. Then ``start = max(t, finish)`` of the last attempt at
that replica and ``finish = start + s[i]``: a retry of request ``i`` does
the work ``s[i]`` again.

The client abandons an attempt at ``t + tau`` if it has no response then,
but the replica has no cancel: it still does the whole work of the
abandoned attempt, and the attempts behind it wait for that work. An
attempt succeeds if ``finish - t <= tau``.

A run takes its events in the order of ``(time, request, attempt,
kind)``, with the send of an attempt before its timeout. At the timeout of
a failed attempt, the retry policy decides if the client sends a retry and
when. A request succeeds if one of its attempts succeeds.

Nothing here imports torch or numpy.
"""

from __future__ import annotations

import heapq
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .dispatch_draws import DispatchError
from .dispatch_replicas import MAX_REPLICAS
from .retry_policies import POLICIES, Backoff, RetryBudget, backoff_delay

SEND, TIMEOUT = 0, 1
EVENT_RULE = (
    "the events run in the order of (time, request, attempt, kind), with the "
    "send (kind 0) before the timeout (kind 1); the timeout of attempt j of "
    "a request comes at its send plus tau, and only for an attempt that "
    "failed; a request succeeds if one of its attempts succeeds"
)
FLEET_RULE = (
    "each attempt sent at t goes to the replica with the fewest attempts with "
    "finish > t, the lowest index on a tie; start = max(t, the finish of the "
    "last attempt at that replica), finish = start + s[i]; an attempt "
    "succeeds if finish - t <= tau; a replica does the whole work of an "
    "abandoned attempt, with no cancel"
)


@dataclass(frozen=True)
class Attempt:
    """One attempt of one request at one replica."""

    request: int
    number: int
    send_ns: int
    replica: int
    start_ns: int
    finish_ns: int
    work_ns: int
    timed_out: bool


class Fleet:
    """``n`` equal FIFO replicas and the finish times of their attempts."""

    def __init__(self, replicas: int, timeout_ns: int) -> None:
        if type(replicas) is not int or not 1 <= replicas <= MAX_REPLICAS:
            raise DispatchError(f"a fleet must have 1 to {MAX_REPLICAS} replicas")
        if type(timeout_ns) is not int or timeout_ns < 1:
            raise DispatchError("the timeout must be an integer >= 1 ns")
        self.timeout_ns = timeout_ns
        self.finishes: list[list[int]] = [[] for _ in range(replicas)]
        self.last_ns = 0

    def held(self, time: int) -> list[int]:
        """The attempts at each replica with ``finish > time``."""

        return [len(times) - bisect_right(times, time) for times in self.finishes]

    def send(self, request: int, number: int, time: int, work: int) -> Attempt:
        """Send one attempt; the send times must not go back."""

        if time < self.last_ns:
            raise DispatchError("the attempts must come in the order of their time")
        self.last_ns = time
        counts = self.held(time)
        replica = min(range(len(counts)), key=lambda index: (counts[index], index))
        times = self.finishes[replica]
        start = max(time, times[-1]) if times else time
        finish = start + work
        times.append(finish)
        return Attempt(
            request,
            number,
            time,
            replica,
            start,
            finish,
            work,
            finish - time > self.timeout_ns,
        )


@dataclass(frozen=True)
class RetryRun:
    """The attempts of one run, in the order of their send."""

    policy: str
    attempts: tuple[Attempt, ...]
    requests: int

    def of(self, request: int) -> tuple[Attempt, ...]:
        return tuple(item for item in self.attempts if item.request == request)


def run_retry(
    times: Sequence[int],
    services: Sequence[int],
    replicas: int,
    timeout_ns: int,
    max_retries: int,
    policy: str,
    *,
    seed: int = 0,
    backoff: Backoff | None = None,
    ratio: Fraction | None = None,
) -> RetryRun:
    """Send each request at its time and its retries under ``policy``."""

    if policy not in POLICIES:
        raise DispatchError(f"the policy must be one of {POLICIES}")
    if len(times) != len(services) or not times:
        raise DispatchError("each request needs one time and one service time")
    if list(times) != sorted(times):
        raise DispatchError("the request times must not go back")
    if type(max_retries) is not int or not 0 <= max_retries <= 8:
        raise DispatchError("the retries must be an integer in [0, 8]")
    if policy == "backoff" and backoff is None:
        raise DispatchError("the backoff policy needs a backoff")
    budget = RetryBudget(ratio) if policy == "budget" else None
    fleet = Fleet(replicas, timeout_ns)
    events = [(time, index, 0, SEND) for index, time in enumerate(times)]
    heapq.heapify(events)
    attempts = []
    while events:
        time, request, number, kind = heapq.heappop(events)
        if kind == SEND:
            if number == 0 and budget is not None:
                budget.first()
            attempt = fleet.send(request, number, time, services[request])
            attempts.append(attempt)
            if attempt.timed_out:
                heapq.heappush(events, (time + timeout_ns, request, number, TIMEOUT))
            continue
        retry = number + 1
        if policy == "no-retry" or retry > max_retries:
            continue
        if budget is not None and not budget.allow():
            continue
        delay = 0
        if policy == "backoff":
            delay = backoff_delay(seed, request, retry, backoff)
        heapq.heappush(events, (time + delay, request, retry, SEND))
    return RetryRun(policy, tuple(attempts), len(times))
