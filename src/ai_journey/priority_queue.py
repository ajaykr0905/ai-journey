"""One central queue with two request classes in front of identical replicas.

Each replica serves one request at a time, and a request in service runs to
its end: no policy here preempts a request. The central queue keeps one
FIFO line for each class. When a replica frees at time ``t`` and a request
waits, the policy picks the class whose head starts at ``t``. When no
request waits, the next arrival starts at once on a free replica. Thus no
replica is idle while a request waits: each policy is work conserving.

- ``fifo`` takes the head that arrived first, over both classes, so it is
  the FCFS queue of the replica dispatch lab.
- ``strict`` takes the interactive head when an interactive request waits.
  A batch request starts only when no interactive request waits, so at a
  high interactive load a batch request can wait for a long time.

The service time of a request does not depend on its class or on the
policy. Nothing here imports torch or numpy.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_replicas, checked_requests
from .priority_classes import BATCH, CLASSES, INTERACTIVE

FIFO = "fifo"
STRICT = "strict"
POLICIES = (FIFO, STRICT)
QUEUE_RULE = (
    "one FIFO line for each class in front of c identical replicas; when a "
    "replica frees at t, every request with a[i] <= t joins the line of its "
    "class and the policy picks the line whose head starts at t; with no "
    "request in a line, the next request starts at its arrival; a request "
    "runs to its end, so start[i] + s[i] is its finish"
)
POLICY_RULES = {
    FIFO: "take the head that arrived first, over both classes",
    STRICT: (
        "take the interactive head when an interactive request waits, else "
        "the batch head; no preemption"
    ),
}


@dataclass(frozen=True)
class PriorityRun:
    """The per-request times of one run, in nanoseconds."""

    policy: str
    servers: int
    classes: tuple[str, ...]
    arrivals: tuple[int, ...]
    services: tuple[int, ...]
    starts: tuple[int, ...]
    waits: tuple[int, ...]
    sojourns: tuple[int, ...]

    def of_class(self, name: str) -> tuple[int, ...]:
        """The index of each request of one class, in arrival order."""

        return tuple(index for index, found in enumerate(self.classes) if found == name)


def checked_classes(value: object, count: int) -> tuple[str, ...]:
    if type(value) not in (list, tuple) or len(value) != count:
        raise DispatchError("each request must have one class")
    if any(item not in CLASSES for item in value):
        raise DispatchError(f"each class must be one of {list(CLASSES)}")
    return tuple(value)


def _pick(policy: str, lines: dict[str, deque[int]]) -> str:
    interactive, batch = lines[INTERACTIVE], lines[BATCH]
    if not batch:
        return INTERACTIVE
    if not interactive:
        return BATCH
    if policy == STRICT:
        return INTERACTIVE
    return INTERACTIVE if interactive[0] < batch[0] else BATCH


def run_priority(
    arrivals: Sequence[int],
    services: Sequence[int],
    classes: Sequence[str],
    servers: int,
    policy: str,
) -> PriorityRun:
    """Serve the requests of both classes with one policy."""

    arrivals, services = checked_requests(arrivals, services)
    classes = checked_classes(classes, len(arrivals))
    servers = checked_replicas(servers)
    if policy not in POLICIES:
        raise DispatchError(f"the policy must be one of {list(POLICIES)}")
    count = len(arrivals)
    free = [0] * servers
    lines: dict[str, deque[int]] = {name: deque() for name in CLASSES}
    starts = [0] * count
    joined = 0
    for _ in range(count):
        time = free[0]
        if not lines[INTERACTIVE] and not lines[BATCH]:
            time = max(time, arrivals[joined])
        while joined < count and arrivals[joined] <= time:
            lines[classes[joined]].append(joined)
            joined += 1
        request = lines[_pick(policy, lines)].popleft()
        starts[request] = time
        heapq.heapreplace(free, time + services[request])
    waits = tuple(start - arrival for start, arrival in zip(starts, arrivals))
    return PriorityRun(
        policy,
        servers,
        classes,
        arrivals,
        services,
        tuple(starts),
        waits,
        tuple(wait + service for wait, service in zip(waits, services)),
    )
