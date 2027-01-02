"""Open-loop arrivals sent to a fleet of equal replicas, with admission.

Each replica is one FIFO server with no limit on its queue, as in the
replica dispatch lab. The balancer sends request ``i`` to replica ``r = i
mod n``, round-robin, and then the admission policy admits or rejects it.
A rejected request gets an answer at once and uses no replica time. An
admitted request has ``start[i] = max(a[i], finish[j])`` for the admitted
request ``j`` before ``i`` at the same replica, ``wait[i] = start[i] -
a[i]``, ``finish[i] = start[i] + s[i]`` and ``sojourn[i] = finish[i] -
a[i]``. ``held[i]`` counts the admitted requests at replica ``r`` with
``finish > a[i]``, in its queue or in service.

The policies:

- ``admit-all`` admits each request. Above a load of 1 the queues grow
  with no bound, so the wait of the last request grows with the run.

Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_replicas, checked_requests

SHED_RULE = (
    "request i goes to replica r = i mod n; the policy admits or rejects it at "
    "a[i]; a rejected request uses no replica time; an admitted request has "
    "start[i] = max(a[i], finish[j]) for the admitted request j before i at "
    "replica r, wait[i] = start[i] - a[i], finish[i] = start[i] + s[i] and "
    "sojourn[i] = finish[i] - a[i]; held[i] counts the admitted requests at "
    "replica r with finish > a[i]; total[i] counts the admitted requests of the "
    "fleet with finish > a[i]; free[r] is the finish of the last admitted "
    "request at replica r, or 0"
)
POLICY_RULES = {
    "admit-all": "each request is admitted",
    "bounded-queue": "request i is rejected when held[i] >= B, the bound",
    "global-limit": "request i is rejected when total[i] >= L, the limit",
    "wait-limit": (
        "request i is rejected when e[i] + m > D, with e[i] = max(0, free[r] - "
        "a[i]) the expected wait, m the mean service time and D the SLO"
    ),
}
LIMITED = ("bounded-queue", "global-limit", "wait-limit")
POLICIES = tuple(POLICY_RULES)


@dataclass(frozen=True)
class ShedRun:
    """The per-request times of one run, in nanoseconds.

    The start, finish, wait and sojourn of a rejected request are None.
    """

    replicas: int
    policy: str
    limit: int | None
    arrivals: tuple[int, ...]
    services: tuple[int, ...]
    assigned: tuple[int, ...]
    admitted: tuple[bool, ...]
    held: tuple[int, ...]
    totals: tuple[int, ...]
    starts: tuple[int | None, ...]
    finishes: tuple[int | None, ...]

    @property
    def waits(self) -> tuple[int, ...]:
        """The wait of each admitted request, in order."""

        return tuple(
            start - arrival
            for arrival, start in zip(self.arrivals, self.starts)
            if start is not None
        )

    @property
    def sojourns(self) -> tuple[int, ...]:
        """The sojourn time of each admitted request, in order."""

        return tuple(
            finish - arrival
            for arrival, finish in zip(self.arrivals, self.finishes)
            if finish is not None
        )

    @property
    def rejected(self) -> int:
        return self.admitted.count(False)


def _admit(
    policy: str, limit: int | None, held: int, total: int, expected: Fraction
) -> bool:
    if policy == "wait-limit":
        return expected <= limit
    if policy == "bounded-queue":
        return held < limit
    if policy == "global-limit":
        return total < limit
    return True


def run_shed(
    arrivals: Sequence[int],
    services: Sequence[int],
    replicas: int,
    policy: str,
    *,
    limit: int | None = None,
    mean_service: Fraction | None = None,
) -> ShedRun:
    """Send each arrival round-robin and admit it by the policy.

    The wait limit needs the mean service time ``mean_service``, and no
    other policy takes one.
    """

    arrivals, services = checked_requests(arrivals, services)
    replicas = checked_replicas(replicas)
    if policy not in POLICIES:
        raise DispatchError(f"the policy must be one of {POLICIES}")
    if policy in LIMITED:
        if type(limit) is not int or limit < 1:
            raise DispatchError(f"{policy} needs an integer limit >= 1")
    elif limit is not None:
        raise DispatchError("admit-all takes no limit")
    if policy == "wait-limit":
        if type(mean_service) is not Fraction or mean_service <= 0:
            raise DispatchError("the wait limit needs a Fraction mean_service > 0")
    elif mean_service is not None:
        raise DispatchError("only the wait limit takes a mean service time")
    pending = [deque() for _ in range(replicas)]
    free = [0] * replicas
    assigned, admitted, held, totals, starts, finishes = [], [], [], [], [], []
    for request, (arrival, service) in enumerate(zip(arrivals, services)):
        replica = request % replicas
        for waiting in pending:
            while waiting and waiting[0] <= arrival:
                waiting.popleft()
        queue = pending[replica]
        total = sum(len(waiting) for waiting in pending)
        assigned.append(replica)
        held.append(len(queue))
        totals.append(total)
        if not _admit(
            policy,
            limit,
            len(queue),
            total,
            max(0, free[replica] - arrival) + (mean_service or 0),
        ):
            admitted.append(False)
            starts.append(None)
            finishes.append(None)
            continue
        start = max(arrival, free[replica])
        finish = start + service
        admitted.append(True)
        starts.append(start)
        finishes.append(finish)
        queue.append(finish)
        free[replica] = finish
    return ShedRun(
        replicas,
        policy,
        limit,
        arrivals,
        services,
        tuple(assigned),
        tuple(admitted),
        tuple(held),
        tuple(totals),
        tuple(starts),
        tuple(finishes),
    )
