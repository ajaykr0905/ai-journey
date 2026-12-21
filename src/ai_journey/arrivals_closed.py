"""A closed-loop sender on the same schedule as the open-loop arrivals.

A load test tool with one connection has an intended send time for each
request. It cannot send a request before the previous response arrives,
so a slow response makes the next sends late. When the tool measures each
latency from its own late send, it records the service time only. That is
coordinated omission: the tool and the server agree to leave out the
time that the requests spent behind the slow one.

This module models the sender side only. It does not call the queue
model, so the test can compare the corrected latency with the open-loop
sojourn time of :func:`ai_journey.arrivals_queue.run_queue`.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

from .arrivals_draws import ArrivalsError
from .latency_tails_quantiles import nearest_rank

CLOSED_RULE = (
    "send = max(intended send time, time of the previous response); "
    "recorded latency = response time - send; "
    "corrected latency = response time - intended send time"
)

CONNECTIONS = (1, 2, 4, 8, 16, 32)
CONNECTIONS_RULE = (
    "a sender with c connections sends when one of them is free; a "
    "connection is free when its response arrives; the one server serves "
    "the requests in send order"
)

FIXED_RULE = (
    "fixed concurrency: c connections and no send schedule; each connection "
    "sends its next request when its response arrives; the server is busy "
    "from time 0"
)


@dataclass(frozen=True)
class ClosedRun:
    """The per-request times of one closed-loop run, in nanoseconds."""

    intended: tuple[int, ...]
    services: tuple[int, ...]
    sends: tuple[int, ...]
    finishes: tuple[int, ...]

    @property
    def recorded(self) -> tuple[int, ...]:
        """The latency that a tool which measures from its send records."""

        return tuple(finish - send for send, finish in zip(self.sends, self.finishes))

    @property
    def corrected(self) -> tuple[int, ...]:
        """The latency from the intended send time."""

        return tuple(
            finish - intended for intended, finish in zip(self.intended, self.finishes)
        )

    @property
    def lags(self) -> tuple[int, ...]:
        """How late each request left the sender."""

        return tuple(
            send - intended for intended, send in zip(self.intended, self.sends)
        )

    @property
    def delayed_sends(self) -> int:
        return sum(1 for lag in self.lags if lag > 0)

    @property
    def max_lag_ns(self) -> int:
        return max(self.lags)

    @property
    def sent_by_schedule_end(self) -> int:
        """The requests that left by the last intended send time."""

        return sum(1 for send in self.sends if send <= self.intended[-1])


def _times(values: object, label: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ArrivalsError(f"{label} must be a sequence of integers")
    found = tuple(values)
    if not found or any(type(value) is not int or value < 0 for value in found):
        raise ArrivalsError(f"{label} must be integers >= 0, at least one")
    return found


def run_closed_loop(
    intended: Sequence[int], services: Sequence[int], *, connections: int = 1
) -> ClosedRun:
    """Send each request at its intended time or when a connection is free.

    A connection is free again when its response arrives. The one server
    serves the requests in the order that they were sent.
    """

    intended = _times(intended, "intended send times")
    services = _times(services, "services")
    if len(intended) != len(services):
        raise ArrivalsError("each intended send needs one service time")
    if list(intended) != sorted(intended):
        raise ArrivalsError("intended send times must not decrease")
    if any(service == 0 for service in services):
        raise ArrivalsError("each service time must be at least 1 ns")
    if type(connections) is not int or connections < 1:
        raise ArrivalsError("connections must be an integer >= 1")
    free = [intended[0]] * connections
    sends, finishes = [], []
    server = intended[0]
    for when, service in zip(intended, services):
        send = max(when, heapq.heappop(free))
        server = max(send, server) + service
        heapq.heappush(free, server)
        sends.append(send)
        finishes.append(server)
    return ClosedRun(intended, services, tuple(sends), tuple(finishes))


def closed_loop_block(run: ClosedRun, percentiles: Sequence[str]) -> dict[str, object]:
    """What the closed-loop tool records, and the time that it leaves out.

    ``hidden_ns`` is the corrected percentile minus the recorded percentile.
    It is a difference of two percentiles, not a percentile of differences.
    """

    rows = []
    for item in percentiles:
        recorded = nearest_rank(run.recorded, item)
        corrected = nearest_rank(run.corrected, item)
        rows.append(
            {
                "percentile": item,
                "recorded_ns": recorded,
                "corrected_ns": corrected,
                "hidden_ns": corrected - recorded,
            }
        )
    return {
        "delayed_sends": run.delayed_sends,
        "max_send_lag_ns": run.max_lag_ns,
        "sent_by_schedule_end": run.sent_by_schedule_end,
        "percentiles": rows,
    }


def connection_rows(
    intended: Sequence[int], services: Sequence[int], percentile: str
) -> list[dict[str, object]]:
    """The recorded and the hidden latency for each connection count."""

    rows = []
    for count in CONNECTIONS:
        run = run_closed_loop(intended, services, connections=count)
        recorded = nearest_rank(run.recorded, percentile)
        rows.append(
            {
                "connections": count,
                "delayed_sends": run.delayed_sends,
                "percentile": percentile,
                "recorded_ns": recorded,
                "hidden_ns": nearest_rank(run.corrected, percentile) - recorded,
            }
        )
    return rows


def run_fixed_concurrency(services: Sequence[int], *, connections: int) -> ClosedRun:
    """A test that keeps ``connections`` requests in flight, with no schedule.

    Each connection sends its next request when its response arrives. This
    is a closed loop whose intended send times are all zero.
    """

    found = _times(services, "services")
    return run_closed_loop((0,) * len(found), found, connections=connections)
