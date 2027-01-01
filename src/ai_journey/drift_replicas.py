"""Open-loop arrivals sent to a fleet whose replica speeds change once.

Each replica is one FIFO server, as in the replica speeds lab. The work time
of a request comes from the factor of its replica at the start of its
service: ``work[i] = s[i] * before[r]`` if ``start[i] < T`` and ``s[i] *
after[r]`` if ``start[i] >= T``. Then ``start[i] = max(a[i], finish[j])``
for the request ``j`` before ``i`` at the same replica, ``wait[i] = start[i]
- a[i]`` and ``finish[i] = start[i] + work[i]``.

The reference policies do not learn from the responses:

- ``stale-weighted-round-robin`` is the smooth weighted round-robin of
  nginx with the weights of the fleet before the change, for the whole
  run, as a balancer whose weights an operator set once,
- ``shortest-queue`` counts the requests that each replica holds, in its
  queue or in service, and sends the request to the fewest. It does not
  know the speeds, so the change does not change its rule,
- ``stale-expected-delay`` sends the request to the least ``(c[r] + 1) *
  before[r]``, with the factors before the change for the whole run,
- ``current-expected-delay`` sends the request to the least ``(c[r] + 1) *
  f[r]``, with ``f`` the factors at the arrival: ``before`` if ``a[i] < T``
  and ``after`` if not. It knows each change at once, so it is the best
  case of a balancer that knows the speeds.

Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_requests
from .drift_schedule import Scenario
from .speeds_fleet import weights

DRIFT_RULE = (
    "replica r is one FIFO server: work[i] = s[i] * before[r] if start[i] < T "
    "and s[i] * after[r] if start[i] >= T, start[i] = max(a[i], finish[j]) for "
    "the request j before i at the same replica, wait[i] = start[i] - a[i], "
    "finish[i] = start[i] + work[i], sojourn[i] = wait[i] + work[i]; "
    "in_replica[i] counts the earlier requests at the replica of i with finish "
    "> a[i]"
)
REFERENCE_RULES = {
    "stale-weighted-round-robin": (
        "the smooth weighted round-robin of nginx with the weights lcm(before) / "
        "before[r] of the fleet before the change for the whole run: current[r] "
        "+= weight[r] for each replica r, then i goes to the lowest replica index "
        "with the largest current value, and that value goes down by sum(weight)"
    ),
    "shortest-queue": (
        "request i goes to the lowest replica index with the fewest requests "
        "that have finish > a[i]"
    ),
    "stale-expected-delay": (
        "request i goes to the lowest replica index with the least (c[r] + 1) * "
        "before[r], with c[r] the requests at replica r that have finish > a[i]"
    ),
    "current-expected-delay": (
        "request i goes to the lowest replica index with the least (c[r] + 1) * "
        "f[r], with f = before if a[i] < T and f = after if a[i] >= T"
    ),
}
POLICIES = tuple(REFERENCE_RULES)


@dataclass(frozen=True)
class DriftRun:
    """The per-request times of one run on a scenario, in nanoseconds."""

    scenario: Scenario
    policy: str
    change_ns: int
    arrivals: tuple[int, ...]
    services: tuple[int, ...]
    assigned: tuple[int, ...]
    work: tuple[int, ...]
    starts: tuple[int, ...]
    finishes: tuple[int, ...]
    waits: tuple[int, ...]
    sojourns: tuple[int, ...]
    in_replica: tuple[int, ...]
    estimates_at_change: tuple[int | None, ...] | None = None
    estimates: tuple[int | None, ...] | None = None

    @property
    def per_replica(self) -> tuple[int, ...]:
        """The request count of each replica."""

        return tuple(
            self.assigned.count(replica) for replica in range(self.scenario.replicas)
        )

    @property
    def busy_ns(self) -> tuple[int, ...]:
        """The total work of each replica."""

        busy = [0] * self.scenario.replicas
        for replica, work in zip(self.assigned, self.work):
            busy[replica] += work
        return tuple(busy)


class _Picker:
    """The replica choice of one reference policy, with the state it keeps."""

    def __init__(self, policy: str, scenario: Scenario, change_ns: int) -> None:
        self.policy = policy
        self.scenario = scenario
        self.change_ns = change_ns
        self.weights = weights(scenario.before)
        self.current = [0] * scenario.replicas

    def pick(self, arrival: int, counts: list[int]) -> int:
        if self.policy == "shortest-queue":
            return counts.index(min(counts))
        if self.policy.endswith("expected-delay"):
            fleet = self.scenario.before
            if self.policy == "current-expected-delay":
                fleet = self.scenario.factors(arrival, self.change_ns)
            scores = [(count + 1) * factor for count, factor in zip(counts, fleet)]
            return scores.index(min(scores))
        for replica, weight in enumerate(self.weights):
            self.current[replica] += weight
        replica = self.current.index(max(self.current))
        self.current[replica] -= sum(self.weights)
        return replica


def run_drift(
    arrivals: Sequence[int],
    services: Sequence[int],
    scenario: Scenario,
    change_ns: int,
    policy: str,
) -> DriftRun:
    """Send each arrival to the replica that the policy picks."""

    arrivals, services = checked_requests(arrivals, services)
    if type(scenario) is not Scenario:
        raise DispatchError("the scenario must come from checked_scenario")
    if type(change_ns) is not int or change_ns < 0:
        raise DispatchError("the change time must be an integer >= 0")
    if policy not in POLICIES:
        raise DispatchError(f"the policy must be one of {POLICIES}")
    picker = _Picker(policy, scenario, change_ns)
    pending = [deque() for _ in range(scenario.replicas)]
    free = [0] * scenario.replicas
    assigned, work, starts, finishes, waits, in_replica = [], [], [], [], [], []
    for arrival, service in zip(arrivals, services):
        for queue in pending:
            while queue and queue[0] <= arrival:
                queue.popleft()
        replica = picker.pick(arrival, [len(queue) for queue in pending])
        start = max(arrival, free[replica])
        cost = service * scenario.factors(start, change_ns)[replica]
        finish = start + cost
        assigned.append(replica)
        work.append(cost)
        in_replica.append(len(pending[replica]))
        starts.append(start)
        waits.append(start - arrival)
        finishes.append(finish)
        pending[replica].append(finish)
        free[replica] = finish
    return DriftRun(
        scenario,
        policy,
        change_ns,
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
