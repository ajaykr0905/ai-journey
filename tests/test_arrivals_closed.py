from __future__ import annotations

import pytest

from ai_journey.arrivals_closed import (
    CLOSED_RULE,
    closed_loop_block,
    run_closed_loop,
    run_fixed_concurrency,
)
from ai_journey.arrivals_draws import ArrivalsError
from ai_journey.arrivals_queue import run_queue


def test_a_sender_that_waits_for_each_response_starts_late_after_a_slow_one() -> None:
    run = run_closed_loop((0, 10, 20, 100), (25, 5, 5, 5))

    assert run.sends == (0, 25, 30, 100)
    assert run.finishes == (25, 30, 35, 105)
    assert run.lags == (0, 15, 10, 0)
    assert run.delayed_sends == 2
    assert run.max_lag_ns == 15


def test_the_recorded_latency_is_the_service_time_only() -> None:
    run = run_closed_loop((0, 10, 20, 100), (25, 5, 5, 5))

    assert run.recorded == (25, 5, 5, 5)
    assert run.recorded == run.services


def test_the_corrected_latency_is_the_open_loop_sojourn() -> None:
    intended = (0, 3, 4, 9, 30, 31, 32, 60)
    services = (7, 2, 9, 1, 4, 4, 4, 2)
    run = run_closed_loop(intended, services)

    assert run.corrected == (7, 6, 14, 10, 4, 7, 10, 2)
    assert run.corrected == run_queue(intended, services).sojourns
    assert all(
        corrected == recorded + lag
        for corrected, recorded, lag in zip(run.corrected, run.recorded, run.lags)
    )


def test_a_sender_behind_the_schedule_sends_less_before_the_schedule_ends() -> None:
    run = run_closed_loop((0, 1, 2, 3), (10, 10, 10, 10))

    assert run.sends == (0, 10, 20, 30)
    assert run.sent_by_schedule_end == 1
    assert run_closed_loop((0, 20, 40), (5, 5, 5)).sent_by_schedule_end == 3


def test_closed_loop_inputs_follow_the_queue_rules() -> None:
    with pytest.raises(ArrivalsError, match="one service time"):
        run_closed_loop((0, 1), (1,))
    with pytest.raises(ArrivalsError, match="must not decrease"):
        run_closed_loop((5, 1), (1, 1))
    with pytest.raises(ArrivalsError, match="at least 1 ns"):
        run_closed_loop((0, 1), (1, 0))
    with pytest.raises(ArrivalsError, match="integers >= 0"):
        run_closed_loop((0, True), (1, 1))


def test_the_closed_loop_rule_names_the_send_and_both_latencies() -> None:
    for word in ("previous response", "send", "intended", "corrected", "recorded"):
        assert word in CLOSED_RULE


def test_the_closed_loop_block_gives_what_the_tool_records_and_what_it_hides() -> None:
    run = run_closed_loop((0, 10, 20, 100), (25, 5, 5, 5))

    assert closed_loop_block(run, ("50", "100")) == {
        "delayed_sends": 2,
        "max_send_lag_ns": 15,
        "sent_by_schedule_end": 4,
        "percentiles": [
            {"percentile": "50", "recorded_ns": 5, "corrected_ns": 15, "hidden_ns": 10},
            {
                "percentile": "100",
                "recorded_ns": 25,
                "corrected_ns": 25,
                "hidden_ns": 0,
            },
        ],
    }


def test_a_closed_loop_block_on_time_hides_nothing() -> None:
    run = run_closed_loop((0, 20, 40), (5, 6, 7))
    block = closed_loop_block(run, ("50", "99"))

    assert block["delayed_sends"] == 0
    assert block["max_send_lag_ns"] == 0
    assert {item["hidden_ns"] for item in block["percentiles"]} == {0}


def test_a_second_connection_sends_before_the_first_response_arrives() -> None:
    run = run_closed_loop((0, 10, 20, 100), (25, 5, 5, 5), connections=2)

    assert run.sends == (0, 10, 25, 100)
    assert run.finishes == (25, 30, 35, 105)
    assert run.recorded == (25, 20, 10, 5)
    assert run.lags == (0, 0, 5, 0)


def test_more_connections_record_more_of_the_wait_but_finish_at_the_same_times() -> (
    None
):
    intended = (0, 3, 4, 9, 30, 31, 32, 60)
    services = (7, 2, 9, 1, 4, 4, 4, 2)
    queue = run_queue(intended, services)
    previous = None
    for connections in range(1, 10):
        run = run_closed_loop(intended, services, connections=connections)
        assert run.finishes == queue.finishes
        assert run.corrected == queue.sojourns
        if previous is not None:
            assert all(a >= b for a, b in zip(run.recorded, previous.recorded))
        previous = run
    assert previous.sends == intended
    assert previous.recorded == queue.sojourns


def test_the_connection_count_is_an_integer_of_at_least_one() -> None:
    for bad in (0, -1, True, 1.0, "2"):
        with pytest.raises(ArrivalsError, match="connections"):
            run_closed_loop((0, 1), (1, 1), connections=bad)


def test_a_fixed_concurrency_test_keeps_the_server_busy_from_the_start() -> None:
    run = run_fixed_concurrency((4, 2, 6, 1, 3), connections=2)

    assert run.sends == (0, 0, 4, 6, 12)
    assert run.finishes == (4, 6, 12, 13, 16)
    assert run.recorded == (4, 6, 8, 7, 4)


def test_fixed_concurrency_latency_is_the_sum_of_the_last_services() -> None:
    services = (7, 2, 9, 1, 4, 4, 4, 2, 5, 3)
    for connections in (1, 2, 3, 5):
        run = run_fixed_concurrency(services, connections=connections)
        assert run.finishes[-1] == sum(services)
        for index, latency in enumerate(run.recorded):
            first = max(0, index - connections + 1)
            assert latency == sum(services[first : index + 1])


def test_fixed_concurrency_needs_services_and_connections() -> None:
    with pytest.raises(ArrivalsError, match="at least 1 ns"):
        run_fixed_concurrency((1, 0), connections=1)
    with pytest.raises(ArrivalsError, match="connections"):
        run_fixed_concurrency((1, 1), connections=0)
