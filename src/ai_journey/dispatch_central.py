"""One central FIFO queue in front of several servers.

The central queue holds every request that waits. Each server takes the
next request in arrival order when it frees. Thus request ``i`` starts at
``max(a[i], f)``, with ``f`` the earliest time when a server is free. This
is the FCFS queue with ``c`` servers. With Poisson arrivals and general
service times, queueing theory calls it M/G/c.

A load balancer cannot hold the requests itself without this queue, but
the least-work policy gives each request the same wait: the server that
frees first is the one with the least work left. The tests compare the two
runs. Nothing here imports torch or numpy.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

from .dispatch_replicas import checked_replicas, checked_requests

CENTRAL_RULE = (
    "one FIFO queue for c servers: start[i] = max(a[i], f) with f the least "
    "free time of the c servers, the server of i is free again at finish[i] "
    "= start[i] + s[i]; in_system[i] counts the earlier requests with "
    "finish > a[i]"
)


@dataclass(frozen=True)
class CentralRun:
    """The per-request times of one central-queue run, in nanoseconds."""

    servers: int
    arrivals: tuple[int, ...]
    services: tuple[int, ...]
    starts: tuple[int, ...]
    finishes: tuple[int, ...]
    waits: tuple[int, ...]
    sojourns: tuple[int, ...]
    in_system: tuple[int, ...]


def run_central(
    arrivals: Sequence[int], services: Sequence[int], servers: int
) -> CentralRun:
    """Serve each arrival in order on the server that frees first."""

    arrivals, services = checked_requests(arrivals, services)
    servers = checked_replicas(servers)
    free = [0] * servers
    open_finishes: list[int] = []
    starts, finishes, waits, in_system = [], [], [], []
    for arrival, service in zip(arrivals, services):
        start = max(arrival, heapq.heappop(free))
        finish = start + service
        heapq.heappush(free, finish)
        while open_finishes and open_finishes[0] <= arrival:
            heapq.heappop(open_finishes)
        in_system.append(len(open_finishes))
        heapq.heappush(open_finishes, finish)
        starts.append(start)
        waits.append(start - arrival)
        finishes.append(finish)
    return CentralRun(
        servers,
        arrivals,
        services,
        tuple(starts),
        tuple(finishes),
        tuple(waits),
        tuple(wait + service for wait, service in zip(waits, services)),
        tuple(in_system),
    )
