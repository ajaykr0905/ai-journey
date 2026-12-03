"""Reduce the tick durations of the Day 87 passes to per-request metrics.

A tick ends when its new tokens reach host memory, so each time of a
request is the end of one tick of its pass, counted from the pass start:

- send: the end of the tick before its admission tick, or 0 at tick 0.
  In the closed loop, the client sends the request at that moment;
- first token: the end of its admission tick;
- last token: the end of the tick of its last token.

The metrics follow the definitions of ``vllm bench serve``: TTFT is
``first - send``, so it equals the duration of the admission tick. TPOT is
``(last - first) // (n - 1)`` for ``n`` output tokens, the mean time of
each token after the first, floored to a nanosecond. The end-to-end
latency is ``last - send``. The output throughput of a pass is its output
tokens over its wall time, the sum of its ticks.

Each side pools the requests of all its timed passes. The statistics are
the nearest-rank quartiles of ``memory_access_benchmark.summarize_timings``
with the nearest-rank p90 of ``serving_analysis``. The IQR is p75 - p25.
The throughput of a side divides its tokens by the median wall time, one
division of exact integers, so a verifier with its own code gets the same
bits. The slower and the faster quarter of the passes give its range.
Nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate

from .memory_access_benchmark import summarize_timings
from .memory_access_pattern import MemoryAccessError
from .serve_load_config import ServeLoadError
from .serve_load_mix import LoadRequest, Schedule
from .serving_analysis import nearest_rank_percentile

NS_PER_SECOND = 1_000_000_000
METRIC_RULE = (
    "with E[t] the end of tick t from the pass start and E[-1] = 0, a request "
    "admitted at tick a with its last token at tick c and n output tokens has "
    "ttft_ns = E[a] - E[a - 1], tpot_ns = (E[c] - E[a]) // (n - 1) and "
    "e2e_ns = E[c] - E[a - 1]; each side pools every request of its timed passes"
)
STATISTICS_RULE = (
    "nearest rank: sorted samples[ceil(p * n / 100) - 1] for p in 25, 50, 75 "
    "and 90; median is p50 and IQR is p75 - p25; no interpolation"
)
RATE_RULE = (
    "output_tokens_per_second = output_tokens * 10**9 / median wall_ns of the "
    "timed passes, one division of exact integers; the range uses the p75 "
    "(slower) and the p25 (faster) wall_ns"
)
TICK_KINDS = ("prefill", "mixed", "decode")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ServeLoadError(message)


def summarize(samples: Sequence[int]) -> dict[str, int]:
    """Nearest-rank count, min, p25, median, p75, p90, max and IQR."""

    values = tuple(samples)
    try:
        summary = summarize_timings(values)
    except MemoryAccessError as error:
        raise ServeLoadError(str(error)) from error
    return {**summary.to_mapping(), "p90_ns": nearest_rank_percentile(values, 90)}


def tick_ends(tick_ns: Sequence[int]) -> tuple[int, ...]:
    """The end of each tick, in nanoseconds from the start of its pass."""

    _require(
        bool(tick_ns) and all(type(value) is int and value > 0 for value in tick_ns),
        "tick_ns must hold positive integer nanoseconds",
    )
    return tuple(accumulate(tick_ns))


def request_times(
    requests: tuple[LoadRequest, ...], schedule: Schedule, tick_ns: Sequence[int]
) -> dict[str, list[int]]:
    """TTFT, TPOT and end-to-end latency of each request of one pass."""

    _require(len(tick_ns) == len(schedule.ticks), "one duration for each tick")
    ends = tick_ends(tick_ns)
    times: dict[str, list[int]] = {"ttft_ns": [], "tpot_ns": [], "e2e_ns": []}
    for request in requests:
        admitted = schedule.admitted_tick[request.index]
        completed = schedule.completed_tick[request.index]
        send = ends[admitted - 1] if admitted else 0
        first, last = ends[admitted], ends[completed]
        times["ttft_ns"].append(first - send)
        times["tpot_ns"].append((last - first) // (request.output_tokens - 1))
        times["e2e_ns"].append(last - send)
    return times


def side_statistics(
    requests: tuple[LoadRequest, ...],
    schedule: Schedule,
    passes: Sequence[Sequence[int]],
) -> dict[str, object]:
    """Pool the timed passes of one side into its metric table row."""

    _require(bool(passes), "a side needs at least one timed pass")
    pooled: dict[str, list[int]] = {"ttft_ns": [], "tpot_ns": [], "e2e_ns": []}
    kinds: dict[str, list[int]] = {kind: [] for kind in TICK_KINDS}
    walls = []
    for tick_ns in passes:
        for name, values in request_times(requests, schedule, tick_ns).items():
            pooled[name].extend(values)
        for tick, duration in zip(schedule.ticks, tick_ns, strict=True):
            kinds[tick.kind].append(duration)
        walls.append(sum(tick_ns))
    tokens = schedule.total_tokens
    wall = summarize(walls)
    return {
        "batch_size": schedule.batch_size,
        "ticks": len(schedule.ticks),
        "output_tokens": tokens,
        "tokens_per_tick": tokens / len(schedule.ticks),
        "timed_passes": len(passes),
        "ttft": summarize(pooled["ttft_ns"]),
        "tpot": summarize(pooled["tpot_ns"]),
        "e2e": summarize(pooled["e2e_ns"]),
        "wall": wall,
        "output_tokens_per_second": tokens * NS_PER_SECOND / wall["median_ns"],
        "output_tokens_per_second_range": [
            tokens * NS_PER_SECOND / wall["p75_ns"],
            tokens * NS_PER_SECOND / wall["p25_ns"],
        ],
        "tick_kinds": {
            kind: {"ticks_per_pass": len(values) // len(passes), **summarize(values)}
            for kind, values in kinds.items()
            if values
        },
    }
