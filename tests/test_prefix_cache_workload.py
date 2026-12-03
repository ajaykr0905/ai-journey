"""Tests of the seeded Day 87 workloads and their closed-loop prefix cache runs."""

from hashlib import sha256
from pathlib import Path

import pytest

from ai_journey.inference_paging import plan_paged_allocation, plan_shared_prefix
from ai_journey.prefix_cache_blocks import PrefixCacheError
from ai_journey.prefix_cache_config import load_config
from ai_journey.prefix_cache_lifecycle import KVCacheManager
from ai_journey.prefix_cache_workload import (
    FewShot,
    MultiTurnChat,
    RequestSpec,
    SharedSystemPrompt,
    TokenRange,
    cold_kv_sha256,
    draw_length,
    draw_tokens,
    run_grid,
    run_workload,
    stream_words,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-87-prefix-cache.json")
GRID = CONFIG.grid


@pytest.fixture(scope="module")
def runs():
    return {(r.workload, r.block_size, r.cache_tokens): r for r in run_grid(GRID)}


def test_the_stream_is_sha256_counter_blocks_of_its_label_and_seed():
    digest = sha256(b"ai-journey-prefix-cache:demo:87:0").digest()
    second = sha256(b"ai-journey-prefix-cache:demo:87:1").digest()
    words = stream_words(87, "demo", 9)

    assert words[0] == int.from_bytes(digest[:4], "big")
    assert words[7] == int.from_bytes(digest[28:], "big")
    assert words[8] == int.from_bytes(second[:4], "big")
    assert draw_tokens(87, "demo", 3, 10) == tuple(word % 10 for word in words[:3])
    assert draw_length(87, "demo", 5, 9) == 5 + words[0] % 5
    assert stream_words(87, "other", 3) != words[:3]
    with pytest.raises(PrefixCacheError):
        stream_words(87, "Bad Label", 1)


def test_every_shared_prompt_request_starts_with_one_system_prompt():
    workload = GRID.workloads[0]
    requests = workload.build(GRID.seed, GRID.vocab_size)
    system = requests[0].prompt[: workload.system_tokens]

    assert len(requests) == workload.requests == 48
    for spec in requests:
        assert spec.prompt[: workload.system_tokens] == system
        user = len(spec.prompt) - workload.system_tokens
        assert workload.user_tokens.low <= user <= workload.user_tokens.high
        assert spec.after is None
    assert len({spec.prompt[workload.system_tokens :] for spec in requests}) == 48
    assert workload.build(GRID.seed, GRID.vocab_size) == requests


def test_each_chat_turn_resends_the_whole_history_of_its_conversation():
    workload = GRID.workloads[1]
    requests = workload.build(GRID.seed, GRID.vocab_size)
    by_id = {spec.request_id: spec for spec in requests}

    # Turns go out turn by turn, so turn 1 of every chat follows every turn 0.
    assert [spec.request_id for spec in requests[:9]] == [
        *(f"chat-{chat:02d}-turn-00" for chat in range(8)),
        "chat-00-turn-01",
    ]
    for spec in requests:
        if spec.after is None:
            continue
        before = by_id[spec.after]
        history = before.prompt + before.output
        assert spec.prompt[: len(history)] == history
        new = len(spec.prompt) - len(history)
        assert workload.user_tokens.low <= new <= workload.user_tokens.high


def test_each_few_shot_request_starts_with_one_of_the_templates():
    workload = GRID.workloads[2]
    templates = [
        workload.template(GRID.seed, GRID.vocab_size, k)
        for k in range(workload.templates)
    ]
    requests = workload.build(GRID.seed, GRID.vocab_size)
    used = set()

    for spec in requests:
        matches = [k for k, t in enumerate(templates) if spec.prompt[: len(t)] == t]
        assert len(matches) == 1
        used.add(matches[0])
    assert used == set(range(workload.templates))
    assert len(templates[0]) >= workload.instruction_tokens + 6 * 60


def test_every_run_reads_the_same_kv_as_a_run_with_no_cache(runs):
    cold = {
        workload.name: cold_kv_sha256(workload.build(GRID.seed, GRID.vocab_size))
        for workload in GRID.workloads
    }

    assert len(runs) == 3 * 2 * 3
    for (name, _, _), result in runs.items():
        assert result.kv_sha256 == cold[name]
        assert result.stats.requests == 48
        assert result.stats.peak_logical_blocks >= result.stats.peak_used_blocks


def test_the_system_prompt_hits_its_whole_blocks_at_every_cache_size(runs):
    workload = GRID.workloads[0]

    for size in GRID.block_sizes:
        whole = workload.system_tokens // size * size
        for tokens in GRID.cache_tokens:
            result = runs[(workload.name, size, tokens)]
            # The system blocks stay in use, so no eviction can reach them.
            assert result.stats.hit_tokens == (workload.requests - 1) * whole
            assert result.stats.peak_used_blocks < result.stats.peak_logical_blocks


def test_a_tight_cache_evicts_chat_history_between_turns(runs):
    small, middle, large = (
        runs[("multi-turn-chat", 16, tokens)] for tokens in GRID.cache_tokens
    )

    assert small.stats.evictions > 0 and small.admission_waits > 0
    assert large.stats.evictions == 0 and large.admission_waits == 0
    assert small.stats.hit_rate < middle.stats.hit_rate < large.stats.hit_rate


def test_a_batch_with_an_aligned_shared_prefix_matches_the_paging_lab():
    # The Day 61 paging helpers charge one shared prefix plus whole-page suffixes.
    prefix = tuple(range(64))
    suffixes = (5, 16, 17, 40)
    manager = KVCacheManager(64, 16)
    for index, length in enumerate(suffixes):
        tail = tuple(1000 * (index + 1) + t for t in range(length))
        manager.admit(f"q{index}", prefix + tail)

    pages = plan_paged_allocation(suffixes, block_tokens=16, bytes_per_token=1)
    shared = plan_shared_prefix(
        tuple(64 + length for length in suffixes),
        shared_prefix_tokens=64,
        bytes_per_token=1,
    )
    assert manager.pool.used_count() == 64 // 16 + pages.blocks
    assert shared.physical_tokens == 64 + sum(suffixes)
    assert manager.stats().hit_tokens == 3 * 64
    manager.check(content=True)


def spec(name, prompt, output, after=None):
    return RequestSpec(name, prompt, output, after)


def test_run_workload_refuses_requests_that_cannot_run():
    big = (spec("a", tuple(range(40)), (1,)),)
    with pytest.raises(PrefixCacheError, match="more blocks than the cache"):
        run_workload(
            big, workload="few-shot", block_size=4, cache_tokens=32, max_running=2
        )
    twice = (spec("a", (1,), (2,)), spec("a", (3,), (4,)))
    with pytest.raises(PrefixCacheError, match="repeats"):
        run_workload(
            twice, workload="few-shot", block_size=4, cache_tokens=32, max_running=2
        )
    early = (spec("a", (1,), (2,), "b"), spec("b", (3,), (4,)))
    with pytest.raises(PrefixCacheError, match="earlier request"):
        run_workload(
            early, workload="few-shot", block_size=4, cache_tokens=32, max_running=2
        )
    with pytest.raises(PrefixCacheError, match="unknown workload"):
        run_workload(
            (spec("a", (1,), (2,)),),
            workload="chat",
            block_size=4,
            cache_tokens=32,
            max_running=2,
        )
    with pytest.raises(PrefixCacheError):
        RequestSpec("a", (), (1,), None)
    with pytest.raises(PrefixCacheError):
        RequestSpec("a", (1,), (1,), "a")


def test_a_turn_waits_for_its_previous_turn_and_reuses_its_output():
    workload = MultiTurnChat(1, 3, TokenRange(5, 5), TokenRange(3, 3), TokenRange(4, 4))
    requests = workload.build(7, 50)
    result = run_workload(
        requests,
        workload="multi-turn-chat",
        block_size=2,
        cache_tokens=64,
        max_running=4,
    )

    # Turn lengths: 5 + 4, then 9 + 3 + 4, then 16 + 3 + 4.
    assert [len(r.prompt) for r in requests] == [5, 12, 19]
    assert result.stats.hit_tokens == 8 + 16
    assert result.steps == 12 and result.kv_sha256 == cold_kv_sha256(requests)


def test_workload_specs_refuse_bad_shapes():
    with pytest.raises(PrefixCacheError):
        TokenRange(5, 4)
    with pytest.raises(PrefixCacheError):
        TokenRange(True, 4)
    with pytest.raises(PrefixCacheError):
        SharedSystemPrompt(0, 10, TokenRange(1, 2), TokenRange(1, 2))
    with pytest.raises(PrefixCacheError):
        MultiTurnChat(8, 200, TokenRange(1, 2), TokenRange(1, 2), TokenRange(1, 2))
    with pytest.raises(PrefixCacheError):
        FewShot(4, 2, 10, 2, (1, 2), TokenRange(1, 2), TokenRange(1, 2))
