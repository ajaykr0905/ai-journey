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

Nothing here imports torch or numpy.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .dispatch_draws import DispatchError
from .dispatch_replicas import MAX_REPLICAS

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
