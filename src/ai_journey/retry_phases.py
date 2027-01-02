"""The numbers of a retry run, for a set of requests.

For the requests of a set, a block gives:

- ``attempts`` and ``retries``, and the amplification ``attempts /
  requests``, the attempts that the fleet gets for each request,
- ``successes``, the requests with one attempt that succeeds, and the
  success rate ``successes / requests``,
- ``first_try_successes``, the requests whose first try succeeds,
- ``busy_ns``, the work of all their attempts, and ``wasted_ns``, the work
  of the attempts that timed out: the replica did it, but the client had
  abandoned it. ``wasted_share = wasted_ns / busy_ns``,
- the nearest-rank percentiles of the latency of each request that
  succeeds, from its first send to the finish of its attempt that
  succeeds, or ``null`` if no request succeeds.

The phases split the requests by their arrival: before the pulse, in the
pulse and after the pulse. A request keeps its phase for all its attempts,
so the retries of a pulse request that go out after the pulse count in
the pulse phase.

Nothing here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction

from .dispatch_draws import DispatchError
from .latency_tails_quantiles import nearest_rank
from .matmul_model_traffic import decimal_text
from .retry_pulse import PHASES, Requests
from .retry_replicas import Attempt, RetryRun

BLOCK_RULE = (
    "amplification = attempts / requests; success_rate = successes / "
    "requests, where a request succeeds if one attempt has finish - send <= "
    "tau; wasted_ns = the work of the attempts that timed out; wasted_share "
    "= wasted_ns / busy_ns; latency = finish of the attempt that succeeds - "
    "the time of the request"
)


PHASE_RULE = (
    "a request is in the phase of its arrival: before, pulse or after; all "
    "its attempts count in that phase"
)


def by_request(run: RetryRun) -> list[list[Attempt]]:
    """The attempts of each request, in the order of their send."""

    found: list[list[Attempt]] = [[] for _ in range(run.requests)]
    for attempt in run.attempts:
        found[attempt.request].append(attempt)
    return found


def _ratio(top: int, below: int, places: int) -> str:
    return decimal_text(Fraction(top, below), places)


def block(
    grouped: Sequence[Sequence[Attempt]],
    times: Sequence[int],
    chosen: Iterable[int],
    percentiles: tuple[str, ...],
) -> dict[str, object]:
    """The numbers of the requests ``chosen``."""

    chosen = tuple(chosen)
    if not chosen:
        raise DispatchError("a block needs one request or more")
    attempts = successes = first = busy = wasted = 0
    latencies = []
    for request in chosen:
        items = grouped[request]
        attempts += len(items)
        busy += sum(item.work_ns for item in items)
        wasted += sum(item.work_ns for item in items if item.timed_out)
        first += not items[0].timed_out
        good = [item for item in items if not item.timed_out]
        if good:
            successes += 1
            latencies.append(good[0].finish_ns - times[request])
    return {
        "requests": len(chosen),
        "attempts": attempts,
        "retries": attempts - len(chosen),
        "amplification": _ratio(attempts, len(chosen), 3),
        "successes": successes,
        "success_rate": _ratio(successes, len(chosen), 4),
        "first_try_successes": first,
        "busy_ns": busy,
        "wasted_ns": wasted,
        "wasted_share": _ratio(wasted, busy, 4),
        "latency_ns": [
            {
                "percentile": item,
                "latency_ns": nearest_rank(latencies, item) if latencies else None,
            }
            for item in percentiles
        ],
    }


def run_block(
    run: RetryRun, times: Sequence[int], percentiles: tuple[str, ...]
) -> dict[str, object]:
    """The numbers of every request of the run."""

    return block(by_request(run), times, range(run.requests), percentiles)


def phase_requests(requests: Requests, name: str) -> tuple[int, ...]:
    """The requests of the phase ``name``."""

    if name not in PHASES:
        raise DispatchError(f"the phase must be one of {PHASES}")
    return tuple(
        index for index in range(len(requests.times)) if requests.phase(index) == name
    )


def phase_blocks(
    run: RetryRun, requests: Requests, percentiles: tuple[str, ...]
) -> list[dict[str, object]]:
    """A block for each phase, in the order before, pulse and after."""

    grouped = by_request(run)
    return [
        {
            "phase": name,
            **block(
                grouped, requests.times, phase_requests(requests, name), percentiles
            ),
        }
        for name in PHASES
    ]
