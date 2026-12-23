"""Replica runs whose load balancer learns the speeds from the responses.

The replicas follow the rules of the replica speeds lab: replica ``r`` is
one FIFO server with the slowdown factor ``f[r]``, so it serves request
``i`` in ``work[i] = s[i] * f[r]`` ns. The balancer does not know ``f`` or
``s``. When request ``j`` finishes, its response gives the balancer the
work time ``work[j]`` that the replica reports and the response time
``finish[j] - a[j]`` that the balancer measures. At the arrival of request
``i``, the balancer has the responses with ``finish[j] <= a[i]``, in the
order of their finish and then of their index.

The ``learned-expected-delay`` policy keeps an EWMA estimate ``e[r]`` of
the reported work time of each replica. It sends request ``i`` to the
replica with the least ``(c[r] + 1) * e[r]``, with ``c[r]`` the requests
that the replica holds, and to the lowest index on a tie. With the exact
factors in place of ``e``, this is the shortest expected delay policy of
the speeds lab.

The ``learned-weighted-round-robin`` policy is the smooth weighted
round-robin of nginx with the integer weight ``round(10**6 * min(e) /
e[r])`` of each replica, or 1 if that is 0. Exact weights ``1 / e[r]`` would
give the current values a longer denominator at each request. The fastest
replica always has the weight 10**6, so the weights keep one scale when the
first responses move the estimates from 1 to about 10**6 ns. The weights
change after each response, and the current values keep their state.

The ``peak-ewma`` policy learns from the response times instead, with the
peak form of the estimate, as the peak EWMA balancers of Finagle and
Linkerd do. Here the decay counts responses, not time. It sends request
``i`` to the least ``(c[r] + 1) * e[r]``. A response time holds the wait,
so this estimate grows with the queue of a replica as well as with its
factor. Nothing here imports torch or numpy.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_requests
from .learned_estimate import Estimates
from .speeds_fleet import checked_fleet
from .speeds_replicas import SpeedsRun

RESPONSE_RULE = (
    "the response of request j gives the work time work[j] that its replica "
    "reports and the response time finish[j] - a[j]; at a[i] the balancer has "
    "the responses with finish[j] <= a[i], in the order of finish[j] and then j"
)
LEARNED_RULES = {
    "learned-expected-delay": (
        "request i goes to the lowest replica index with the least (c[r] + 1) * "
        "e[r], with c[r] the requests at replica r that have finish > a[i] and "
        "e[r] the EWMA of the work times of the responses of replica r"
    ),
    "learned-weighted-round-robin": (
        "the smooth weighted round-robin of nginx with the weight w[r] = "
        "max(1, round(10**6 * min(e) / e[r])) at a[i]: current[r] += w[r] for "
        "each replica r, then i goes to the "
        "lowest replica index with the largest current value, and that value "
        "goes down by sum(w); each current value starts at 0"
    ),
    "peak-ewma": (
        "request i goes to the lowest replica index with the least (c[r] + 1) * "
        "e[r], with e[r] the peak EWMA of the response times of replica r"
    ),
}
LEARNED_POLICIES = tuple(LEARNED_RULES)
WEIGHT_SCALE = 10**6


def learned_weights(estimates: Sequence[Fraction]) -> tuple[int, ...]:
    """The integer weight of each replica, in the ratio of ``1 / e[r]``.

    The fastest replica has the weight ``WEIGHT_SCALE``.
    """

    fastest = min(estimates)
    return tuple(max(1, round(WEIGHT_SCALE * fastest / value)) for value in estimates)


@dataclass(frozen=True)
class LearnedRun:
    """One run and the estimate of each replica after every response."""

    run: SpeedsRun
    estimates: tuple[int | None, ...]


class _Balancer:
    """The replica choice of one policy, from the responses it has seen."""

    def __init__(self, policy: str, fleet: tuple[int, ...], alpha: Fraction) -> None:
        self.policy = policy
        self.peak = policy == "peak-ewma"
        self.learned = Estimates(len(fleet), alpha, peak=self.peak)
        self.current = [0] * len(fleet)

    def respond(self, replica: int, work: int, sojourn: int) -> None:
        self.learned.update(replica, sojourn if self.peak else work)

    def pick(self, counts: list[int]) -> int:
        estimates = self.learned.values()
        if self.policy == "learned-weighted-round-robin":
            weights = learned_weights(estimates)
            for replica, weight in enumerate(weights):
                self.current[replica] += weight
            replica = self.current.index(max(self.current))
            self.current[replica] -= sum(weights)
            return replica
        scores = [(count + 1) * value for count, value in zip(counts, estimates)]
        return scores.index(min(scores))

    def estimates(self) -> tuple[int | None, ...]:
        return self.learned.known()


def run_learned(
    arrivals: Sequence[int],
    services: Sequence[int],
    fleet: Sequence[int],
    policy: str,
    alpha: Fraction,
) -> LearnedRun:
    """Send each arrival to the replica that the learning balancer picks."""

    arrivals, services = checked_requests(arrivals, services)
    fleet = checked_fleet(fleet)
    if policy not in LEARNED_RULES:
        raise DispatchError(f"the policy must be one of {LEARNED_POLICIES}")
    balancer = _Balancer(policy, fleet, alpha)
    pending = [deque() for _ in fleet]
    responses: list[tuple[int, int, int, int, int]] = []
    free = [0] * len(fleet)
    assigned, work, starts, finishes, waits, in_replica = [], [], [], [], [], []
    for request, (arrival, service) in enumerate(zip(arrivals, services)):
        while responses and responses[0][0] <= arrival:
            _, _, replica, cost, sojourn = heapq.heappop(responses)
            balancer.respond(replica, cost, sojourn)
        for queue in pending:
            while queue and queue[0] <= arrival:
                queue.popleft()
        replica = balancer.pick([len(queue) for queue in pending])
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
        heapq.heappush(responses, (finish, request, replica, cost, finish - arrival))
    while responses:
        _, _, replica, cost, sojourn = heapq.heappop(responses)
        balancer.respond(replica, cost, sojourn)
    run = SpeedsRun(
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
    return LearnedRun(run, balancer.estimates())
