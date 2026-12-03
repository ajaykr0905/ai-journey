"""Tick durations reduce to TTFT, TPOT, latency and throughput exactly."""

import pytest

from ai_journey.serve_load_config import ServeLoadError
from ai_journey.serve_load_mix import LoadRequest, build_mix, closed_loop_schedule
from ai_journey.serve_load_stats import (
    request_times,
    side_statistics,
    summarize,
    tick_ends,
)
from test_serve_load_config import small_config

TWO = (LoadRequest(0, (1, 2, 3), 3), LoadRequest(1, (4, 5), 2))


def test_summarize_uses_nearest_ranks_and_adds_p90():
    summary = summarize(range(1, 11))

    assert summary == {
        "count": 10,
        "min_ns": 1,
        "p25_ns": 3,
        "median_ns": 5,
        "p75_ns": 8,
        "max_ns": 10,
        "iqr_ns": 5,
        "p90_ns": 9,
    }
    with pytest.raises(ServeLoadError):
        summarize([])
    with pytest.raises(ServeLoadError):
        summarize([3, 0])


def test_tick_ends_are_prefix_sums_of_positive_durations():
    assert tick_ends([10, 20, 30]) == (10, 30, 60)
    for bad in ([], [1, 0], [1, 2.0], [True]):
        with pytest.raises(ServeLoadError, match="positive integer"):
            tick_ends(bad)


def test_one_slot_sends_each_request_when_the_last_one_returns():
    schedule = closed_loop_schedule(TWO, 1, 6)

    times = request_times(TWO, schedule, [10, 20, 30, 40, 50])

    # Ends are 10, 30, 60, 100 and 150; the second request is sent at 60.
    assert times == {"ttft_ns": [10, 40], "tpot_ns": [25, 50], "e2e_ns": [60, 90]}


def test_a_shared_admission_tick_gives_both_requests_its_duration_as_ttft():
    schedule = closed_loop_schedule(TWO, 2, 6)

    times = request_times(TWO, schedule, [7, 11, 13])

    assert schedule.admitted_tick == (0, 0)
    assert times == {"ttft_ns": [7, 7], "tpot_ns": [12, 11], "e2e_ns": [31, 18]}


def test_a_pass_needs_one_duration_for_each_tick():
    schedule = closed_loop_schedule(TWO, 1, 6)

    with pytest.raises(ServeLoadError, match="one duration for each tick"):
        request_times(TWO, schedule, [10, 20])


def test_a_side_pools_its_passes_and_divides_tokens_by_the_median_wall():
    requests = build_mix(small_config())
    schedule = closed_loop_schedule(requests, 2, 14)
    count = len(schedule.ticks)
    passes = [[1000 + 10 * k] * count for k in range(5)]

    row = side_statistics(requests, schedule, passes)

    walls = [sum(item) for item in passes]
    tokens = sum(request.output_tokens for request in requests)
    assert row["output_tokens"] == tokens == schedule.total_tokens
    assert row["timed_passes"] == 5
    assert row["ttft"]["count"] == row["e2e"]["count"] == 5 * len(requests)
    assert row["wall"]["median_ns"] == walls[2]
    assert row["output_tokens_per_second"] == tokens * 10**9 / walls[2]
    assert row["output_tokens_per_second_range"] == [
        tokens * 10**9 / walls[3],
        tokens * 10**9 / walls[1],
    ]
    assert row["tokens_per_tick"] == tokens / count
    kinds = row["tick_kinds"]
    assert set(kinds) <= {"prefill", "mixed", "decode"}
    assert sum(kind["ticks_per_pass"] for kind in kinds.values()) == count
    assert kinds["prefill"]["median_ns"] == 1020


def test_a_side_needs_a_timed_pass():
    schedule = closed_loop_schedule(TWO, 1, 6)

    with pytest.raises(ServeLoadError, match="timed pass"):
        side_statistics(TWO, schedule, [])
