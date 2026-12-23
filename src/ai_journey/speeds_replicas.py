"""Open-loop arrivals sent to replicas of unequal speed.

Each replica is one FIFO server, as in the replica dispatch lab. Replica
``r`` has the slowdown factor ``f[r]``, so it serves request ``i`` in
``work[i] = s[i] * f[r]`` ns:

- ``start[i] = max(a[i], finish[j])``, with ``j`` the request before ``i``
  at the same replica,
- ``wait[i] = start[i] - a[i]`` and ``finish[i] = start[i] + work[i]``.

A policy picks the replica of each request. The policies that do not look
at the replicas:

- ``random`` sends request ``i`` to a seeded uniform choice,
- ``round-robin`` sends request ``i`` to replica ``i mod n``,
- ``weighted-random`` draws ``u`` uniform in ``[0, W)``, with ``W`` the sum
  of the weights, and sends the request to the first replica whose running
  sum of weights is above ``u``,
- ``weighted-round-robin`` is the smooth weighted round-robin of nginx.
  Each replica keeps a current value. For each request, each current value
  goes up by the weight of its replica. The request goes to the replica
  with the largest current value, and that value goes down by ``W``.

The ``shortest-queue`` policy counts the requests that each replica
holds, in its queue or in service, when the request arrives. It sends the
request to the replica with the fewest, and to the lowest such index on a
tie. It does not know the speed of a replica. The
``shortest-expected-delay`` policy multiplies the count plus one by the
factor of the replica, and sends the request to the lowest score.

The ``least-work`` policy sends the request to the replica with the least
work left, ``max(0, free - a[i])``, with ``free`` the finish of the last
request of that replica. It does not count the work that the new request
adds, so it can pick a slow replica that finishes the request later.
The ``earliest-finish`` policy adds that work, ``s[i] * f[r]``, and sends
the request to the replica where it finishes first.

The random and round-robin policies send the same share of the requests to
each replica, so a slow replica gets more work than its share of the
capacity. The two weighted policies send each replica a share of the
requests in the ratio of its speed. Weighted round-robin also spreads the
requests of a slow replica evenly over each cycle of ``W`` requests. A request
that arrives at the time when another one finishes sees that replica
without it. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

from .dispatch_draws import DispatchError, choice
from .dispatch_replicas import checked_requests
from .speeds_fleet import checked_fleet, weights

SPEEDS_RULE = (
    "replica r is one FIFO server with the slowdown factor f[r]: work[i] = "
    "s[i] * f[r], start[i] = max(a[i], finish[j]) for the request j before i "
    "at the same replica, wait[i] = start[i] - a[i], finish[i] = start[i] + "
    "work[i], sojourn[i] = wait[i] + work[i]; in_replica[i] counts the "
    "earlier requests at the replica of i with finish > a[i]"
)
POLICY_RULES = {
    "random": "request i goes to draw 0 of request i over the n replicas",
    "round-robin": "request i goes to replica i mod n",
    "weighted-random": (
        "request i takes u, draw 0 of request i over W = sum(weight), and goes "
        "to the first replica r with u < weight[0] + ... + weight[r]"
    ),
    "weighted-round-robin": (
        "the smooth weighted round-robin of nginx: for request i, current[r] "
        "+= weight[r] for each replica r, then i goes to the lowest replica "
        "index with the largest current value, and that value goes down by W; "
        "each current value starts at 0"
    ),
    "shortest-queue": (
        "request i goes to the lowest replica index with the fewest requests "
        "that have finish > a[i]"
    ),
    "shortest-expected-delay": (
        "request i goes to the lowest replica index with the least (c[r] + 1) "
        "* f[r], with c[r] the requests at replica r that have finish > a[i]"
    ),
    "least-work": (
        "request i goes to the lowest replica index with the least work left "
        "max(0, free - a[i]), with free the finish of its last request or 0"
    ),
    "earliest-finish": (
        "request i goes to the lowest replica index with the least "
        "max(0, free - a[i]) + s[i] * f[r], the time to its finish there"
    ),
}
POLICIES = tuple(POLICY_RULES)


@dataclass(frozen=True)
class SpeedsRun:
    """The per-request times of one run on a fleet, in nanoseconds."""

    fleet: tuple[int, ...]
    policy: str
    arrivals: tuple[int, ...]
    services: tuple[int, ...]
    assigned: tuple[int, ...]
    work: tuple[int, ...]
    starts: tuple[int, ...]
    finishes: tuple[int, ...]
    waits: tuple[int, ...]
    sojourns: tuple[int, ...]
    in_replica: tuple[int, ...]

    @property
    def per_replica(self) -> tuple[int, ...]:
        """The request count of each replica."""

        return tuple(self.assigned.count(replica) for replica in range(len(self.fleet)))

    @property
    def busy_ns(self) -> tuple[int, ...]:
        """The total work of each replica."""

        busy = [0] * len(self.fleet)
        for replica, work in zip(self.assigned, self.work):
            busy[replica] += work
        return tuple(busy)


class _Picker:
    """The replica choice of one policy, with the state that it keeps."""

    def __init__(self, policy: str, seed: int, fleet: tuple[int, ...]) -> None:
        self.policy = policy
        self.seed = seed
        self.fleet = fleet
        self.weights = weights(fleet)
        self.bounds = tuple(accumulate(self.weights))
        self.current = [0] * len(fleet)

    def pick(
        self, request: int, service: int, counts: list[int], backlog: list[int]
    ) -> int:
        if self.policy == "earliest-finish":
            ends = [left + service * f for left, f in zip(backlog, self.fleet)]
            return ends.index(min(ends))
        if self.policy == "least-work":
            return backlog.index(min(backlog))
        if self.policy == "shortest-queue":
            return counts.index(min(counts))
        if self.policy == "shortest-expected-delay":
            scores = [(count + 1) * factor for count, factor in zip(counts, self.fleet)]
            return scores.index(min(scores))
        if self.policy == "random":
            return choice(self.seed, request, 0, len(self.fleet))
        if self.policy == "weighted-random":
            draw = choice(self.seed, request, 0, self.bounds[-1])
            return bisect_right(self.bounds, draw)
        if self.policy == "weighted-round-robin":
            for replica, weight in enumerate(self.weights):
                self.current[replica] += weight
            replica = self.current.index(max(self.current))
            self.current[replica] -= self.bounds[-1]
            return replica
        return request % len(self.fleet)


def run_speeds(
    arrivals: Sequence[int],
    services: Sequence[int],
    fleet: Sequence[int],
    policy: str,
    *,
    seed: int = 0,
) -> SpeedsRun:
    """Send each arrival to the replica that the policy picks."""

    arrivals, services = checked_requests(arrivals, services)
    fleet = checked_fleet(fleet)
    if policy not in POLICY_RULES:
        raise DispatchError(f"the policy must be one of {POLICIES}")
    picker = _Picker(policy, seed, fleet)
    # Each replica keeps the finish times of its requests that can still be
    # in the system. They increase, because each replica is FIFO.
    pending = [deque() for _ in fleet]
    free = [0] * len(fleet)
    assigned, work, starts, finishes, waits, in_replica = [], [], [], [], [], []
    for request, (arrival, service) in enumerate(zip(arrivals, services)):
        for queue in pending:
            while queue and queue[0] <= arrival:
                queue.popleft()
        counts = [len(queue) for queue in pending]
        backlog = [max(0, finish - arrival) for finish in free]
        replica = picker.pick(request, service, counts, backlog)
        cost = service * fleet[replica]
        start = max(arrival, free[replica])
        finish = start + cost
        assigned.append(replica)
        work.append(cost)
        in_replica.append(len(pending[replica]))
        starts.append(start)
        waits.append(start - arrival)
        finishes.append(finish)
        pending[replica].append(finish)
        free[replica] = finish
    return SpeedsRun(
        fleet,
        policy,
        arrivals,
        services,
        tuple(assigned),
        tuple(work),
        tuple(starts),
        tuple(finishes),
        tuple(waits),
        tuple(wait + cost for wait, cost in zip(waits, work)),
        tuple(in_replica),
    )
