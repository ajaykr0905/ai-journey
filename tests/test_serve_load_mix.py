"""The seeded mix is fixed by the config, and the schedule is a closed loop."""

from pathlib import Path

import pytest

from ai_journey.serve_load_config import ServeLoadError, load_config
from ai_journey.serve_load_mix import (
    LoadRequest,
    build_mix,
    closed_loop_schedule,
    draw,
    mix_sha256,
    resident_tokens,
)
from test_serve_load_config import small_config

ROOT = Path(__file__).resolve().parents[1]
PINNED = load_config(ROOT / "config/day-87-serve-load.json")
# A change of the draw rule or of the pinned config changes this digest.
PINNED_MIX_SHA256 = "2b1dcf4ae5b479f5f28eaf79ae557a08b7a1df70ca5ac4bb9ea85267bc994166"


def test_draw_is_a_bounded_pure_function():
    values = [draw(87, index, "prompt_tokens", 8, 64) for index in range(500)]

    assert values == [draw(87, index, "prompt_tokens", 8, 64) for index in range(500)]
    assert min(values) == 8 and max(values) == 64
    assert draw(87, 0, "prompt_tokens", 5, 5) == 5
    assert draw(87, 0, "prompt_tokens", 0, 2**40) != draw(
        88, 0, "prompt_tokens", 0, 2**40
    )


def test_the_pinned_mix_has_a_fixed_digest_and_declared_bounds():
    requests = build_mix(PINNED)
    spec = PINNED.requests

    assert len(requests) == spec.count == 64
    assert [request.request_id for request in requests[:3]] == ["r000", "r001", "r002"]
    assert all(
        spec.min_prompt_tokens <= len(request.prompt) <= spec.max_prompt_tokens
        and spec.min_output_tokens <= request.output_tokens <= spec.max_output_tokens
        and all(0 <= token < PINNED.model.vocab_size for token in request.prompt)
        for request in requests
    )
    assert mix_sha256(requests) == PINNED_MIX_SHA256
    assert build_mix(PINNED) == requests


def test_one_slot_serves_the_requests_one_after_another():
    requests = build_mix(small_config())
    schedule = closed_loop_schedule(requests, 1, 14)
    starts = []
    total = 0
    for request in requests:
        starts.append(total)
        total += request.output_tokens

    assert list(schedule.admitted_tick) == starts
    assert len(schedule.ticks) == total == schedule.total_tokens
    assert set(schedule.slots) == {0}
    assert {tick.kind for tick in schedule.ticks} == {"prefill", "decode"}


def test_a_batch_as_large_as_the_mix_admits_every_request_at_once():
    requests = build_mix(small_config())
    schedule = closed_loop_schedule(requests, len(requests), 14)

    assert set(schedule.admitted_tick) == {0}
    assert schedule.ticks[0].kind == "prefill"
    assert len(schedule.ticks) == max(request.output_tokens for request in requests)
    assert sorted(schedule.slots) == list(range(len(requests)))


@pytest.mark.parametrize("batch_size", [1, 2, 3, 4, 16])
def test_the_closed_loop_keeps_the_batch_full_while_requests_wait(batch_size):
    requests = build_mix(PINNED)
    schedule = closed_loop_schedule(requests, batch_size, PINNED.slot_tokens)
    admitted, completed = schedule.admitted_tick, schedule.completed_tick

    for tick in schedule.ticks:
        active = [
            request.index
            for request in requests
            if admitted[request.index] <= tick.index <= completed[request.index]
        ]
        waiting = [r for r in requests if admitted[r.index] > tick.index]
        assert len(active) == len(tick.decoded) + len(tick.admitted)
        assert len(active) <= batch_size
        assert len(active) == batch_size or not waiting
        assert len({schedule.slots[index] for index in active}) == len(active)
    for request in requests:
        index = request.index
        assert completed[index] - admitted[index] + 1 == request.output_tokens
        if admitted[index]:
            # The request starts at the end of the tick in which a slot frees.
            assert admitted[index] - 1 in completed
    assert schedule.total_tokens == sum(r.output_tokens for r in requests)


def test_resident_tokens_count_the_prompt_and_all_but_the_newest_token():
    requests = (LoadRequest(0, (1, 2, 3), 3), LoadRequest(1, (4, 5), 2))
    schedule = closed_loop_schedule(requests, 1, 6)

    assert schedule.admitted_tick == (0, 3)
    assert resident_tokens(requests, schedule) == (3, 4, 5, 2, 3)


@pytest.mark.parametrize(
    ("requests", "batch_size", "slot_tokens", "message"),
    [
        ((), 1, 8, "the mix"),
        ((LoadRequest(1, (1,), 2),), 1, 8, "the mix"),
        ((LoadRequest(0, (1,), 2),), 0, 8, "batch_size"),
        ((LoadRequest(0, (1,), 2),), True, 8, "batch_size"),
        ((LoadRequest(0, (1,), 2),), 1, 1, "slot_tokens"),
        ((LoadRequest(0, (1, 2, 3), 6),), 1, 8, "resident-token budget"),
    ],
)
def test_the_schedule_refuses_a_bad_mix_or_batch(
    requests, batch_size, slot_tokens, message
):
    with pytest.raises(ServeLoadError, match=message):
        closed_loop_schedule(requests, batch_size, slot_tokens)
