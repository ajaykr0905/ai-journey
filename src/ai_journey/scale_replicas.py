"""A fleet of replicas behind one central FIFO queue, event by event.

Each replica serves one request at a time. The requests wait in one FIFO
queue, and a free replica takes the next request at once, the free replica
with the lowest index first. The simulation moves from one event time to
the next. At one time, the finishes come first, then the arrivals, then the
dispatch.

A static fleet holds its replicas from time 0 to the end of the run. The
end of the run is the later of the end of the schedule and the last
finish. The cost of a run is its replica-time: the sum over the replicas of
the ns from the start of the replica to its stop. Nothing here imports
torch or numpy.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_requests

FLEET_RULE = (
    "one FIFO queue in front of the replicas; at one time the finishes go "
    "first, then the arrivals, then the dispatch; a free replica takes the "
    "next request at once, the free replica with the lowest index first; "
    "the end of the run is the later of the end of the schedule and the last "
    "finish; the cost is the sum over the replicas of stop - start in ns"
)
MAX_REPLICAS = 64


@dataclass
class Replica:
    """One replica, its span and the end of its current request."""

    start_ns: int
    ready_ns: int
    stop_ns: int | None = None
    free_ns: int = 0

    def busy(self, now: int) -> bool:
        return self.free_ns > now

    def takes_work(self, now: int) -> bool:
        return self.stop_ns is None and self.ready_ns <= now and not self.busy(now)


@dataclass(frozen=True)
class FleetRun:
    """The per-request times and the replica spans of one run."""

    waits: tuple[int, ...]
    sojourns: tuple[int, ...]
    replica_of: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    end_ns: int

    @property
    def replica_ns(self) -> int:
        return sum(stop - start for start, stop in self.spans)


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

    def next_time(self, now: int, following: int) -> int | None:
        times = [r.free_ns for r in self.replicas if r.stop_ns is None]
        times = [time for time in times if time > now]
        if following < len(self.arrivals):
            times.append(self.arrivals[following])
        return min(times) if times else None


def run_fleet(
    arrivals: Sequence[int],
    services: Sequence[int],
    schedule_end_ns: int,
    initial: int,
) -> FleetRun:
    """Serve the arrivals on a static fleet of ``initial`` replicas."""

    arrivals, services = checked_requests(arrivals, services)
    if type(initial) is not int or not 1 <= initial <= MAX_REPLICAS:
        raise DispatchError(f"a fleet must start with 1 to {MAX_REPLICAS} replicas")
    if type(schedule_end_ns) is not int or schedule_end_ns < 0:
        raise DispatchError("the end of the schedule must be an integer >= 0")
    fleet = _Fleet(arrivals, services, initial)
    following, now = 0, -1
    while True:
        time = fleet.next_time(now, following)
        if time is None:
            break
        now = time
        while following < len(arrivals) and arrivals[following] == now:
            fleet.queue.append(following)
            following += 1
        fleet.dispatch(now)
    end_ns = max(schedule_end_ns, fleet.last_finish)
    waits = tuple(s - a for s, a in zip(fleet.starts, arrivals))
    return FleetRun(
        waits=waits,
        sojourns=tuple(w + s for w, s in zip(waits, services)),
        replica_of=tuple(fleet.replica_of),
        spans=tuple((r.start_ns, end_ns) for r in fleet.replicas),
        end_ns=end_ns,
    )
