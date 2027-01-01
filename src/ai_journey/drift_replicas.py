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

The learned policies of the learned speeds lab do not know the factors or
the change. The response of request ``j`` gives the work time ``work[j]``
and the response time ``finish[j] - a[j]``, and at ``a[i]`` the balancer
has the responses with ``finish[j] <= a[i]``:

- ``learned-expected-delay`` keeps an EWMA ``e[r]`` of the work times of
  each replica and sends the request to the least ``(c[r] + 1) * e[r]``,
- ``learned-weighted-round-robin`` is the smooth weighted round-robin of
  nginx with the weight ``max(1, round(10**6 * min(e) / e[r]))``, so each
  replica keeps a weight of at least 1 and gets some requests,
- ``peak-ewma`` keeps the peak EWMA of the response times instead,
- ``probed-expected-delay`` is learned expected delay, but each ``P``-th
  request is a probe. A probe goes to the replica whose last response is
  the oldest, so a replica that the policy does not pick still sends fresh
  responses.

A replica that gets no request sends no response, so its estimate does not
move. The run also keeps the estimates with the responses up to ``T``, to
show what the balancer knows at the change.

Nothing here imports torch or numpy.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_requests
from .drift_schedule import Scenario
from .learned_estimate import Estimates
from .learned_replicas import learned_weights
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
RESPONSE_RULE = (
    "the response of request j gives the work time work[j] that its replica "
    "reports and the response time finish[j] - a[j]; at a[i] the balancer has "
    "the responses with finish[j] <= a[i], in the order of finish[j] and then "
    "j; the estimates at the change hold the responses with finish[j] <= T"
)
LEARNED_RULES = {
    "learned-expected-delay": (
        "request i goes to the lowest replica index with the least (c[r] + 1) * "
        "e[r], with e[r] the EWMA of the work times of the responses of replica r"
    ),
    "learned-weighted-round-robin": (
        "the smooth weighted round-robin of nginx with the weight w[r] = "
        "max(1, round(10**6 * min(e) / e[r])) at a[i], with e[r] the EWMA of the "
        "work times of replica r: current[r] += w[r] for each replica r, then i "
        "goes to the lowest replica index with the largest current value, and "
        "that value goes down by sum(w)"
    ),
    "peak-ewma": (
        "request i goes to the lowest replica index with the least (c[r] + 1) * "
        "e[r], with e[r] the peak EWMA of the response times of replica r"
    ),
    "probed-expected-delay": (
        "request i with i mod P = P - 1 is a probe: it goes to the lowest replica "
        "index with the least last[r], the finish of the last response of "
        "replica r that the balancer has, or -1 if it has none; each other "
        "request follows learned-expected-delay"
    ),
}
POLICIES = tuple(REFERENCE_RULES) + tuple(LEARNED_RULES)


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
    """The replica choice of one policy, with the state that it keeps."""

    def __init__(
        self,
        policy: str,
        scenario: Scenario,
        change_ns: int,
        alpha: Fraction | None,
        probe_every: int | None,
    ) -> None:
        self.policy = policy
        self.scenario = scenario
        self.change_ns = change_ns
        self.weights = weights(scenario.before)
        self.current = [0] * scenario.replicas
        self.probe_every = probe_every
        self.last = [-1] * scenario.replicas
        self.peak = policy == "peak-ewma"
        self.learned = None
        if policy in LEARNED_RULES:
            self.learned = Estimates(scenario.replicas, alpha, peak=self.peak)

    def respond(self, replica: int, finish: int, work: int, sojourn: int) -> None:
        self.last[replica] = finish
        if self.learned is not None:
            self.learned.update(replica, sojourn if self.peak else work)

    def estimates(self) -> tuple[int | None, ...] | None:
        return None if self.learned is None else self.learned.known()

    def pick(self, request: int, arrival: int, counts: list[int]) -> int:
        if self.probe_every is not None and request % self.probe_every == (
            self.probe_every - 1
        ):
            return self.last.index(min(self.last))
        if self.policy == "shortest-queue":
            return counts.index(min(counts))
        if self.policy.endswith("weighted-round-robin"):
            if self.learned is not None:
                self.weights = learned_weights(self.learned.values())
            for replica, weight in enumerate(self.weights):
                self.current[replica] += weight
            replica = self.current.index(max(self.current))
            self.current[replica] -= sum(self.weights)
            return replica
        if self.learned is not None:
            costs = self.learned.values()
        elif self.policy == "current-expected-delay":
            costs = self.scenario.factors(arrival, self.change_ns)
        else:
            costs = self.scenario.before
        scores = [(count + 1) * cost for count, cost in zip(counts, costs)]
        return scores.index(min(scores))


def run_drift(
    arrivals: Sequence[int],
    services: Sequence[int],
    scenario: Scenario,
    change_ns: int,
    policy: str,
    *,
    alpha: Fraction | None = None,
    probe_every: int | None = None,
) -> DriftRun:
    """Send each arrival to the replica that the policy picks.

    A learned policy needs ``alpha``, and a reference policy takes none. The
    probed policy needs the probe period ``probe_every >= 2``, and no other
    policy takes one.
    """

    arrivals, services = checked_requests(arrivals, services)
    if type(scenario) is not Scenario:
        raise DispatchError("the scenario must come from checked_scenario")
    if type(change_ns) is not int or change_ns < 0:
        raise DispatchError("the change time must be an integer >= 0")
    if policy not in POLICIES:
        raise DispatchError(f"the policy must be one of {POLICIES}")
    if (alpha is None) != (policy in REFERENCE_RULES):
        raise DispatchError("a learned policy needs alpha, and no other policy")
    if policy == "probed-expected-delay":
        if type(probe_every) is not int or probe_every < 2:
            raise DispatchError("the probe period must be an integer >= 2")
    elif probe_every is not None:
        raise DispatchError("only the probed policy takes a probe period")
    picker = _Picker(policy, scenario, change_ns, alpha, probe_every)
    responses: list[tuple[int, int, int, int, int]] = []
    at_change: list[tuple[int | None, ...] | None] = []

    def drain(until: int) -> None:
        while responses and responses[0][0] <= until:
            finish, _, replica, cost, sojourn = heapq.heappop(responses)
            picker.respond(replica, finish, cost, sojourn)

    def feed(until: int) -> None:
        # The balancer sees the responses with finish <= until, in the order
        # of their finish and then of their index. It notes its estimates at
        # the change once it has each response up to the change.
        if not at_change and until >= change_ns:
            drain(change_ns)
            at_change.append(picker.estimates())
        drain(until)

    pending = [deque() for _ in range(scenario.replicas)]
    free = [0] * scenario.replicas
    assigned, work, starts, finishes, waits, in_replica = [], [], [], [], [], []
    for request, (arrival, service) in enumerate(zip(arrivals, services)):
        feed(arrival)
        for queue in pending:
            while queue and queue[0] <= arrival:
                queue.popleft()
        replica = picker.pick(request, arrival, [len(queue) for queue in pending])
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
        heapq.heappush(responses, (finish, request, replica, cost, finish - arrival))
    feed(max([change_ns, *finishes]))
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
        at_change[0],
        picker.estimates(),
    )
