"""A fleet of replicas behind one central FIFO queue, event by event.

Each replica serves one request at a time. The requests wait in one FIFO
queue, and a free replica takes the next request at once, the free replica
with the lowest index first. The simulation moves from one event time to
the next. At one time, the finishes come first, then the replicas that end
their warm-up, then the arrivals, then the dispatch, then the check of the
autoscaler and one more dispatch.

A static fleet holds its replicas from time 0 to the end of the run. An
autoscaled fleet starts with ``initial`` replicas that are ready at time 0.
At each check, the autoscaler can add one replica or remove one:

- a new replica starts at the check and takes work only after
  ``warmup_ns``, but it costs from its start,
- a removed replica is the provisioned replica with the highest index; an
  idle or warming replica stops at the check, and a busy replica drains:
  it takes no new request and stops at the finish of its request.

The checks run while a request is still to come or in the system. The end
of the run is the later of the end of the schedule and the last finish,
and each replica that did not stop stops there. The cost of a run is its
replica-time: the sum over the replicas of the ns from the start of the
replica to its stop. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_requests
from .scale_policy import Autoscaler, Limits, decide, signal_value

FLEET_RULE = (
    "one FIFO queue in front of the replicas; at one time the finishes go "
    "first, then the ends of warm-up, then the arrivals, then the dispatch, "
    "then the check and one more dispatch; a free replica takes the next "
    "request at once, the free ready replica with the lowest index first; "
    "the end of the run is the later of the end of the schedule and the last "
    "finish; the cost is the sum over the replicas of stop - start in ns"
)
SCALE_RULE = (
    "an added replica starts at the check and is ready at start + warmup_ns; "
    "a removed replica is the provisioned one with the highest index; it "
    "stops at the check when it is idle or warms up, or else it drains: it "
    "takes no new request and stops at the finish of its request; the checks "
    "run while a request is still to come or in the system"
)
MAX_REPLICAS = 64


@dataclass
class Replica:
    """One replica, its span and the end of its current request."""

    start_ns: int
    ready_ns: int
    stop_ns: int | None = None
    free_ns: int = 0
    draining: bool = False

    def busy(self, now: int) -> bool:
        return self.free_ns > now

    def provisioned(self) -> bool:
        return self.stop_ns is None and not self.draining

    def takes_work(self, now: int) -> bool:
        return self.provisioned() and self.ready_ns <= now and not self.busy(now)


@dataclass(frozen=True)
class ScaleEvent:
    """One move of the autoscaler and the provisioned count after it."""

    time_ns: int
    move: int
    provisioned: int


@dataclass(frozen=True)
class FleetRun:
    """The per-request times, the replica spans and the events of one run."""

    waits: tuple[int, ...]
    sojourns: tuple[int, ...]
    replica_of: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    events: tuple[ScaleEvent, ...]
    end_ns: int

    @property
    def replica_ns(self) -> int:
        return sum(stop - start for start, stop in self.spans)

    @property
    def max_provisioned(self) -> int:
        """The most replicas that were provisioned at one time."""

        initial = len(self.spans) - sum(1 for e in self.events if e.move == 1)
        return max([initial, *(e.provisioned for e in self.events)])


class _Fleet:
    def __init__(self, arrivals, services, initial: int) -> None:
        self.arrivals, self.services = arrivals, services
        self.replicas = [Replica(0, 0) for _ in range(initial)]
        self.queue: deque[int] = deque()
        self.starts = [0] * len(arrivals)
        self.replica_of = [0] * len(arrivals)
        self.last_finish = 0

    def dispatch(self, now: int) -> None:
        for index, replica in enumerate(self.replicas):
            if not self.queue:
                return
            if replica.takes_work(now):
                request = self.queue.popleft()
                self.starts[request] = now
                self.replica_of[request] = index
                replica.free_ns = now + self.services[request]
                self.last_finish = max(self.last_finish, replica.free_ns)

    def finish(self, now: int) -> None:
        for replica in self.replicas:
            if replica.draining and replica.stop_ns is None and replica.free_ns <= now:
                replica.stop_ns = replica.free_ns

    def in_service(self, now: int) -> int:
        return sum(1 for r in self.replicas if r.stop_ns is None and r.busy(now))

    def provisioned(self) -> list[int]:
        return [i for i, r in enumerate(self.replicas) if r.provisioned()]

    def scale(self, now: int, move: int, warmup_ns: int) -> None:
        if move == 1:
            self.replicas.append(Replica(now, now + warmup_ns))
            return
        replica = self.replicas[self.provisioned()[-1]]
        if replica.busy(now):
            replica.draining = True
        else:
            replica.stop_ns = now

    def next_time(self, now: int, following: int, check: int | None) -> int | None:
        times = [r.free_ns for r in self.replicas if r.stop_ns is None]
        times += [r.ready_ns for r in self.replicas if r.provisioned()]
        times = [time for time in times if time > now]
        if following < len(self.arrivals):
            times.append(self.arrivals[following])
        if check is not None:
            times.append(check)
        return min(times) if times else None


def run_fleet(
    arrivals: Sequence[int],
    services: Sequence[int],
    schedule_end_ns: int,
    initial: int,
    *,
    warmup_ns: int = 0,
    autoscaler: Autoscaler | None = None,
    limits: Limits | None = None,
) -> FleetRun:
    """Serve the arrivals on a static fleet, or on a fleet with an autoscaler."""

    arrivals, services = checked_requests(arrivals, services)
    if type(initial) is not int or not 1 <= initial <= MAX_REPLICAS:
        raise DispatchError(f"a fleet must start with 1 to {MAX_REPLICAS} replicas")
    if type(warmup_ns) is not int or warmup_ns < 0:
        raise DispatchError("the warm-up must be an integer >= 0")
    if type(schedule_end_ns) is not int or schedule_end_ns < 0:
        raise DispatchError("the end of the schedule must be an integer >= 0")
    if (autoscaler is None) != (limits is None):
        raise DispatchError("an autoscaler needs its limits, and limits need one")
    if limits is not None and not limits.min_replicas <= initial <= limits.max_replicas:
        raise DispatchError("the initial fleet must be inside the bounds")
    fleet = _Fleet(arrivals, services, initial)
    following, now = 0, -1
    check = limits.interval_ns if limits is not None else None
    events: list[ScaleEvent] = []
    while True:
        work = following < len(arrivals) or fleet.queue or fleet.in_service(now) > 0
        if check is not None and not work:
            check = None
        time = fleet.next_time(now, following, check)
        if time is None:
            break
        now = time
        fleet.finish(now)
        while following < len(arrivals) and arrivals[following] == now:
            fleet.queue.append(following)
            following += 1
        fleet.dispatch(now)
        if check == now:
            provisioned = len(fleet.provisioned())
            in_system = len(fleet.queue) + fleet.in_service(now)
            value = signal_value(
                autoscaler, in_system, fleet.in_service(now), provisioned
            )
            last = events[-1].time_ns if events else None
            move = decide(autoscaler, limits, value, provisioned, now, last)
            if move:
                fleet.scale(now, move, warmup_ns)
                events.append(ScaleEvent(now, move, provisioned + move))
                fleet.dispatch(now)
            check += limits.interval_ns
    end_ns = max(schedule_end_ns, fleet.last_finish)
    waits = tuple(s - a for s, a in zip(fleet.starts, arrivals))
    return FleetRun(
        waits=waits,
        sojourns=tuple(w + s for w, s in zip(waits, services)),
        replica_of=tuple(fleet.replica_of),
        spans=tuple(
            (r.start_ns, end_ns if r.stop_ns is None else min(r.stop_ns, end_ns))
            for r in fleet.replicas
        ),
        events=tuple(events),
        end_ns=end_ns,
    )
