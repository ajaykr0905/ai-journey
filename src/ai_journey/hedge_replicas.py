"""Open-loop arrivals sent to a fleet of replicas, with hedged requests.

Each replica is one FIFO server with the slowdown factor ``f[r]`` of the
replica speeds lab. The primary copy of request ``i`` goes to the replica
of the weighted random policy of that lab, so each replica has the load of
the fleet. The primary takes ``s[i] * f[r]`` ns on replica ``r``.

With the hedge delay ``d``, the balancer looks at request ``i`` at the time
``a[i] + d``. If no copy of the request has finished by then, it sends a
hedge copy with its own service time ``h[i]`` to the replica, other than
the primary, with the least work left, and to the lowest index on a tie.
The work left of a replica is the rest of the copy in service plus the
work of each copy in its queue. The first copy to finish gives the
response, and the sojourn time of the request ends there.

Two modes handle the other copy:

- ``no-cancel`` lets it run to its end, so its work stays on its replica,
- ``cancel`` takes it out of its queue, or stops it in service at the time
  of the response, so its replica starts the next copy at once.

At one time, the replicas finish first, in the order of their index; then
the arrivals come, and then the hedge checks, in the order of the request.
A copy that finishes at ``a[i] + d`` stops the hedge. Nothing here imports
torch or numpy.
"""

from __future__ import annotations

import heapq
from bisect import bisect_right
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

from .dispatch_draws import DispatchError, choice
from .dispatch_replicas import checked_requests
from .speeds_fleet import checked_fleet, weights

MODES = ("cancel", "no-cancel")
HEDGE_RULE = (
    "replica r is one FIFO server with the slowdown factor f[r]; the primary of "
    "request i takes u, draw 0 of request i over W = sum(weight), and goes to "
    "the first replica r with u < weight[0] + ... + weight[r]; it takes s[i] * "
    "f[r] ns; with the delay d, if no copy has finished by a[i] + d, the copy "
    "with the time h[i] goes to the replica other than the primary with the "
    "least work left, the lowest index on a tie; it takes h[i] * f[r] ns; "
    "sojourn[i] = the first finish of a copy - a[i]; wait[i] = the start of "
    "that copy - a[i]; at one time the finishes come first by replica, then "
    "the arrivals, then the hedge checks, each by request"
)
MODE_RULES = {
    "cancel": (
        "at the first response, the other copy leaves its queue, or stops in "
        "service and keeps only the work that it did"
    ),
    "no-cancel": "the other copy runs to its end",
}
_FINISH, _ARRIVAL, _CHECK = 0, 1, 2


@dataclass(frozen=True)
class HedgeRun:
    """The per-request times and the work of one run, in nanoseconds."""

    fleet: tuple[int, ...]
    delay_ns: int | None
    mode: str
    arrivals: tuple[int, ...]
    primary: tuple[int, ...]
    hedge: tuple[int | None, ...]
    winner: tuple[int, ...]
    waits: tuple[int, ...]
    sojourns: tuple[int, ...]
    busy_ns: tuple[int, ...]
    wasted_ns: int

    @property
    def hedged(self) -> int:
        """The count of requests that sent a copy."""

        return sum(1 for replica in self.hedge if replica is not None)

    @property
    def copy_wins(self) -> int:
        """The count of requests whose copy gave the response."""

        return sum(self.winner)


class _Replica:
    def __init__(self) -> None:
        self.queue: deque[tuple[int, int, int]] = deque()
        self.job: tuple[int, int, int, int] | None = None
        self.token = 0

    def left(self, now: int) -> int:
        rest = 0 if self.job is None else self.job[3] - now
        return rest + sum(work for _, _, work in self.queue)


def run_hedged(
    arrivals: Sequence[int],
    services: Sequence[int],
    copies: Sequence[int],
    fleet: Sequence[int],
    *,
    seed: int,
    delay_ns: int | None,
    mode: str = "cancel",
) -> HedgeRun:
    """Send each request, and its copy after the delay, to the fleet."""

    arrivals, services = checked_requests(arrivals, services)
    _, copies = checked_requests(arrivals, copies)
    fleet = checked_fleet(fleet)
    if mode not in MODES:
        raise DispatchError(f"the mode must be one of {MODES}")
    if delay_ns is not None and (type(delay_ns) is not int or delay_ns < 0):
        raise DispatchError("the hedge delay must be an integer >= 0 or None")
    if delay_ns is not None and len(fleet) < 2:
        raise DispatchError("a hedge needs at least two replicas")
    bounds = tuple(accumulate(weights(fleet)))
    count = len(arrivals)
    replicas = [_Replica() for _ in fleet]
    busy = [0] * len(fleet)
    primary = [0] * count
    hedge: list[int | None] = [None] * count
    winner = [0] * count
    waits = [0] * count
    sojourns = [0] * count
    done = [False] * count
    # The replica of each copy that is in a queue or in service.
    where: dict[tuple[int, int], int] = {}
    wasted = 0
    events: list[tuple[int, int, int, int]] = []
    for index, arrival in enumerate(arrivals):
        events.append((arrival, _ARRIVAL, index, 0))
        if delay_ns is not None:
            events.append((arrival + delay_ns, _CHECK, index, 0))
    heapq.heapify(events)

    def start(replica: int, now: int) -> None:
        server = replicas[replica]
        if server.job is not None or not server.queue:
            return
        request, copy, work = server.queue.popleft()
        server.token += 1
        server.job = (request, copy, now, now + work)
        heapq.heappush(events, (now + work, _FINISH, replica, server.token))

    def send(request: int, copy: int, replica: int, work: int, now: int) -> None:
        replicas[replica].queue.append((request, copy, work))
        where[(request, copy)] = replica
        start(replica, now)

    def cancel(request: int, copy: int, now: int) -> None:
        nonlocal wasted
        replica = where.pop((request, copy), None)
        if replica is None:
            return
        server = replicas[replica]
        if server.job is not None and server.job[:2] == (request, copy):
            did = now - server.job[2]
            busy[replica] += did
            wasted += did
            server.job = None
            start(replica, now)
            return
        server.queue = deque(
            item for item in server.queue if item[:2] != (request, copy)
        )

    while events:
        now, kind, index, token = heapq.heappop(events)
        if kind == _ARRIVAL:
            draw = choice(seed, index, 0, bounds[-1])
            replica = bisect_right(bounds, draw)
            primary[index] = replica
            send(index, 0, replica, services[index] * fleet[replica], now)
        elif kind == _CHECK:
            if done[index]:
                continue
            others = [r for r in range(len(fleet)) if r != primary[index]]
            target = min(others, key=lambda r: (replicas[r].left(now), r))
            hedge[index] = target
            send(index, 1, target, copies[index] * fleet[target], now)
        else:
            server = replicas[index]
            if server.job is None or token != server.token:
                continue
            request, copy, began, _ = server.job
            busy[index] += now - began
            server.job = None
            where.pop((request, copy), None)
            if done[request]:
                wasted += now - began
            else:
                done[request] = True
                winner[request] = copy
                waits[request] = began - arrivals[request]
                sojourns[request] = now - arrivals[request]
                if mode == "cancel":
                    cancel(request, 1 - copy, now)
            start(index, now)
    return HedgeRun(
        fleet,
        delay_ns,
        mode,
        arrivals,
        tuple(primary),
        tuple(hedge),
        tuple(winner),
        tuple(waits),
        tuple(sojourns),
        tuple(busy),
        wasted,
    )
