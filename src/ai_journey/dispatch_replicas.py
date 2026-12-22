"""Open-loop arrivals sent to replicas, each with its own FIFO queue.

A load balancer in front of ``n`` replicas sends each request to one of
them when it arrives. Each replica is one server that takes its requests
in arrival order, so each replica runs the Lindley recursion of the
arrivals lab on its own requests:

- ``start[i] = max(a[i], finish[j])``, with ``j`` the request before ``i``
  at the same replica,
- ``wait[i] = start[i] - a[i]`` and ``finish[i] = start[i] + s[i]``.

A dispatch policy picks the replica of each request. Two policies do not
look at the replicas:

- ``random`` sends request ``i`` to a seeded uniform choice,
- ``round-robin`` sends request ``i`` to replica ``i mod n``.

Two policies count the requests that each replica holds, in its queue or
in service, when the request arrives:

- ``shortest-queue`` sends the request to the replica with the fewest
  requests, and to the lowest such index when two or more tie,
- ``two-choices`` looks at two different seeded replicas only and sends
  the request to the one with fewer requests, or to the first on a tie.

The ``least-work`` policy knows the service time of each request that a
replica holds. It sends the request to the replica whose work frees first,
and to the lowest such index on a tie. Its wait is then the least work
left over all replicas.

A request that arrives at the time when another one finishes sees that
replica without it. Requests at one time arrive in index order. Nothing
here imports torch or numpy.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from .dispatch_draws import DispatchError, choice, two_choices

MAX_REPLICAS = 64
DISPATCH_RULE = (
    "each replica is one FIFO server: start[i] = max(a[i], finish[j]) for the "
    "request j before i at the same replica, wait[i] = start[i] - a[i], "
    "finish[i] = start[i] + s[i], sojourn[i] = wait[i] + s[i]; in_replica[i] "
    "counts the earlier requests at the replica of i with finish > a[i]"
)
POLICY_RULES = {
    "random": "request i goes to draw 0 of request i over the n replicas",
    "round-robin": "request i goes to replica i mod n",
    "shortest-queue": (
        "request i goes to the lowest replica index with the fewest requests "
        "that have finish > a[i]"
    ),
    "two-choices": (
        "request i looks at the two choices of request i only and goes to the "
        "one with fewer requests that have finish > a[i], or to the first on "
        "a tie"
    ),
    "least-work": (
        "request i goes to the lowest replica index with the least work left "
        "max(0, free - a[i]), with free the finish of its last request or 0"
    ),
}
POLICIES = tuple(POLICY_RULES)


@dataclass(frozen=True)
class DispatchRun:
    """The per-request times of one dispatch run, in nanoseconds."""

    replicas: int
    policy: str
    arrivals: tuple[int, ...]
    services: tuple[int, ...]
    assigned: tuple[int, ...]
    starts: tuple[int, ...]
    finishes: tuple[int, ...]
    waits: tuple[int, ...]
    sojourns: tuple[int, ...]
    in_replica: tuple[int, ...]

    @property
    def per_replica(self) -> tuple[int, ...]:
        """The request count of each replica."""

        return tuple(self.assigned.count(replica) for replica in range(self.replicas))

    @property
    def busy_ns(self) -> tuple[int, ...]:
        """The total service time of each replica."""

        busy = [0] * self.replicas
        for replica, service in zip(self.assigned, self.services):
            busy[replica] += service
        return tuple(busy)


def _times(values: object, label: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise DispatchError(f"{label} must be a sequence of integers")
    found = tuple(values)
    if not found or any(type(value) is not int or value < 0 for value in found):
        raise DispatchError(f"{label} must be integers >= 0, at least one")
    return found


def checked_requests(
    arrivals: object, services: object
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The arrival and service times, after a check of each value."""

    arrivals = _times(arrivals, "arrivals")
    services = _times(services, "services")
    if len(arrivals) != len(services):
        raise DispatchError("each arrival needs one service time")
    if list(arrivals) != sorted(arrivals):
        raise DispatchError("arrivals must not decrease")
    if any(service == 0 for service in services):
        raise DispatchError("each service time must be at least 1 ns")
    return arrivals, services


def checked_replicas(value: object) -> int:
    """A replica or server count in ``[1, MAX_REPLICAS]``."""

    if type(value) is not int or not 1 <= value <= MAX_REPLICAS:
        raise DispatchError(f"replicas must be an integer in [1, {MAX_REPLICAS}]")
    return value


def _pick(
    policy: str,
    seed: int,
    request: int,
    replicas: int,
    counts: list[int],
    work: list[int],
) -> int:
    if policy == "random":
        return choice(seed, request, 0, replicas)
    if policy == "round-robin":
        return request % replicas
    if policy == "shortest-queue":
        return counts.index(min(counts))
    if policy == "least-work":
        return work.index(min(work))
    first, second = two_choices(seed, request, replicas)
    return second if counts[second] < counts[first] else first


def run_dispatch(
    arrivals: Sequence[int],
    services: Sequence[int],
    replicas: int,
    policy: str,
    *,
    seed: int = 0,
) -> DispatchRun:
    """Send each arrival to the replica that the policy picks."""

    arrivals, services = checked_requests(arrivals, services)
    replicas = checked_replicas(replicas)
    if policy not in POLICY_RULES:
        raise DispatchError(f"the policy must be one of {POLICIES}")
    # Each replica keeps the finish times of its requests that can still be
    # in the system. They increase, because each replica is FIFO.
    pending = [deque() for _ in range(replicas)]
    free = [0] * replicas
    assigned, starts, finishes, waits, in_replica = [], [], [], [], []
    for request, (arrival, service) in enumerate(zip(arrivals, services)):
        for queue in pending:
            while queue and queue[0] <= arrival:
                queue.popleft()
        counts = [len(queue) for queue in pending]
        work = [max(0, finish - arrival) for finish in free]
        replica = _pick(policy, seed, request, replicas, counts, work)
        start = max(arrival, free[replica])
        finish = start + service
        assigned.append(replica)
        in_replica.append(len(pending[replica]))
        starts.append(start)
        waits.append(start - arrival)
        finishes.append(finish)
        pending[replica].append(finish)
        free[replica] = finish
    return DispatchRun(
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
