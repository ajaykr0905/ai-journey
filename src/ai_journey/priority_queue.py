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
- ``weighted`` with the integer weight ``w`` shares the starts between the
  classes when both classes wait. It uses the smooth weighted round-robin
  of nginx with the weights ``w`` and ``1``, so of each ``w + 1`` starts
  when both classes wait, ``w`` are interactive and one is batch. When only
  one class waits, it takes that class, so it stays work conserving. Thus
  the weight bounds the time that a batch head can wait behind new
  interactive requests.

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
WEIGHTED = "weighted"
POLICIES = (FIFO, STRICT, WEIGHTED)
MAX_WEIGHT = 1000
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
    WEIGHTED: (
        "when both classes wait, add w to the interactive credit and 1 to the "
        "batch credit, take the class with the larger credit, the interactive "
        "class on a tie, and take w + 1 from its credit; when one class waits, "
        "take it and keep the credits"
    ),
}


@dataclass(frozen=True)
class PriorityRun:
    """The per-request times of one run, in nanoseconds."""

    policy: str
    weight: int | None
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


def label(policy: str, weight: int | None = None) -> str:
    """The name of a policy in a report, with its weight when it has one."""

    return f"{policy}-{weight}" if policy == WEIGHTED else policy


def checked_weight(policy: str, weight: object) -> int | None:
    if policy != WEIGHTED:
        if weight is not None:
            raise DispatchError(f"the {policy} policy takes no weight")
        return None
    if type(weight) is not int or not 1 <= weight <= MAX_WEIGHT:
        raise DispatchError(f"the weight must be an integer in [1, {MAX_WEIGHT}]")
    return weight


def _pick(
    policy: str,
    lines: dict[str, deque[int]],
    weight: int | None,
    credits: dict[str, int],
) -> str:
    interactive, batch = lines[INTERACTIVE], lines[BATCH]
    if not batch:
        return INTERACTIVE
    if not interactive:
        return BATCH
    if policy == STRICT:
        return INTERACTIVE
    if policy == WEIGHTED:
        credits[INTERACTIVE] += weight
        credits[BATCH] += 1
        name = INTERACTIVE if credits[INTERACTIVE] >= credits[BATCH] else BATCH
        credits[name] -= weight + 1
        return name
    return INTERACTIVE if interactive[0] < batch[0] else BATCH


def run_priority(
    arrivals: Sequence[int],
    services: Sequence[int],
    classes: Sequence[str],
    servers: int,
    policy: str,
    weight: int | None = None,
) -> PriorityRun:
    """Serve the requests of both classes with one policy."""

    arrivals, services = checked_requests(arrivals, services)
    classes = checked_classes(classes, len(arrivals))
    servers = checked_replicas(servers)
    if policy not in POLICIES:
        raise DispatchError(f"the policy must be one of {list(POLICIES)}")
    weight = checked_weight(policy, weight)
    credits = {name: 0 for name in CLASSES}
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
        request = lines[_pick(policy, lines, weight, credits)].popleft()
        starts[request] = time
        heapq.heapreplace(free, time + services[request])
    waits = tuple(start - arrival for start, arrival in zip(starts, arrivals))
    return PriorityRun(
        policy,
        weight,
        servers,
        classes,
        arrivals,
        services,
        tuple(starts),
        waits,
        tuple(wait + service for wait, service in zip(waits, services)),
    )
