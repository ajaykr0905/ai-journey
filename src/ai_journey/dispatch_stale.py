"""Dispatch from a stale board of the replica state.

The queue-aware policies of ``dispatch_replicas`` see each replica at each
arrival. A real load balancer does not. It reads the replicas from time to
time, keeps the values on a board, and picks replicas from the board until
the next read.

The board reads the replicas at the times ``b = k * refresh_ns``. A request
that arrives in ``[b, b + refresh_ns)`` sees the board of time ``b``. For
each replica, that board holds the count of the requests with ``a < b``
and ``finish > b``. It also holds the work left at ``b``, ``max(0, free -
b)``, with ``free`` the finish of the last request with ``a < b``. The
board reads only at a time when a request arrives in the period, and no
policy uses a board of a period without arrivals.

A board that reads at each slot of the slot arrivals is the fresh policy,
because each slot holds one arrival at most. A board that never reads
again shows empty replicas. The shortest-queue policy then sends each
request to replica 0, and so does the least-work policy. The two-choices
policy takes its first draw, as the random policy does.

The counted policies add the requests that the balancer itself sent to
each replica since the read. With a board that never reads again, those
counts are the sends. The counted shortest-queue policy is then
round-robin, and the counted two-choices policy takes the choice with
fewer sends. Each replica still serves its requests in arrival order.
Nothing here imports torch or numpy.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from .dispatch_draws import DispatchError, two_choices
from .dispatch_replicas import DispatchRun, checked_replicas, checked_requests

BOARD_RULE = (
    "the board reads the replicas at b = k * refresh_ns; a request with a in "
    "[b, b + refresh_ns) sees, for each replica, the count of the requests "
    "with a < b and finish > b, and the work left max(0, free - b), with free "
    "the finish of the last request with a < b or 0"
)
STALE_POLICY_RULES = {
    "stale-shortest-queue": (
        "request i goes to the lowest replica index with the fewest requests "
        "on the board of its period"
    ),
    "stale-two-choices": (
        "request i looks at the two choices of request i only and goes to the "
        "one with fewer requests on the board of its period, or to the first "
        "on a tie"
    ),
    "stale-least-work": (
        "request i goes to the lowest replica index with the least work left "
        "on the board of its period"
    ),
    "counted-shortest-queue": (
        "request i goes to the lowest replica index with the fewest requests "
        "on the board of its period plus the requests sent there in that "
        "period before i"
    ),
    "counted-two-choices": (
        "request i looks at the two choices of request i only and goes to the "
        "one with fewer requests on the board of its period plus the requests "
        "sent there in that period before i, or to the first on a tie"
    ),
}
STALE_POLICIES = tuple(STALE_POLICY_RULES)


def _pick(
    policy: str,
    seed: int,
    request: int,
    board: list[int],
    work: list[int],
    sent: list[int],
) -> int:
    if policy == "stale-shortest-queue":
        return board.index(min(board))
    if policy == "stale-least-work":
        return work.index(min(work))
    counted = [shown + mine for shown, mine in zip(board, sent)]
    if policy == "counted-shortest-queue":
        return counted.index(min(counted))
    shown = counted if policy == "counted-two-choices" else board
    first, second = two_choices(seed, request, len(board))
    return second if shown[second] < shown[first] else first


@dataclass(frozen=True)
class StaleRun:
    """One dispatch run from a board that reads every ``refresh_ns``."""

    refresh_ns: int
    run: DispatchRun

    @property
    def largest_herd(self) -> int:
        """The most requests that one board period sent to one replica."""

        herds: dict[tuple[int, int], int] = {}
        for arrival, replica in zip(self.run.arrivals, self.run.assigned):
            key = (arrival // self.refresh_ns, replica)
            herds[key] = herds.get(key, 0) + 1
        return max(herds.values())


def run_stale(
    arrivals: Sequence[int],
    services: Sequence[int],
    replicas: int,
    policy: str,
    refresh_ns: int,
    *,
    seed: int = 0,
) -> StaleRun:
    """Send each arrival to the replica that the policy picks from the board."""

    arrivals, services = checked_requests(arrivals, services)
    replicas = checked_replicas(replicas)
    if policy not in STALE_POLICY_RULES:
        raise DispatchError(f"the stale policy must be one of {STALE_POLICIES}")
    if type(refresh_ns) is not int or refresh_ns < 1:
        raise DispatchError("refresh_ns must be an integer >= 1")
    # The finish times of each replica, in dispatch order. They increase,
    # because each replica is FIFO.
    done: list[list[int]] = [[] for _ in range(replicas)]
    pending = [deque() for _ in range(replicas)]
    period = None
    board: list[int] = []
    work: list[int] = []
    sent: list[int] = []
    assigned, starts, finishes, waits, in_replica = [], [], [], [], []
    for request, (arrival, service) in enumerate(zip(arrivals, services)):
        start_of_period = arrival - arrival % refresh_ns
        if start_of_period != period:
            # Each earlier request arrived in an earlier period, so before b.
            period = start_of_period
            board = [len(times) - bisect_right(times, period) for times in done]
            work = [max(0, times[-1] - period) if times else 0 for times in done]
            sent = [0] * replicas
        for queue in pending:
            while queue and queue[0] <= arrival:
                queue.popleft()
        replica = _pick(policy, seed, request, board, work, sent)
        sent[replica] += 1
        free = done[replica][-1] if done[replica] else 0
        start = max(arrival, free)
        finish = start + service
        assigned.append(replica)
        in_replica.append(len(pending[replica]))
        starts.append(start)
        waits.append(start - arrival)
        finishes.append(finish)
        done[replica].append(finish)
        pending[replica].append(finish)
    run = DispatchRun(
        replicas,
        policy,
        arrivals,
        services,
        tuple(assigned),
        tuple(starts),
        tuple(finishes),
        tuple(waits),
        tuple(wait + service for wait, service in zip(waits, services)),
        tuple(in_replica),
    )
    return StaleRun(refresh_ns, run)
