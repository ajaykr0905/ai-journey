"""Tests of the per-request KV cache lifecycle, with seeded random property runs."""

import random
from fractions import Fraction

import pytest

from ai_journey import prefix_cache_blocks
from ai_journey.prefix_cache_blocks import MAX_BLOCKS, PrefixCacheError, prefix_keys
from ai_journey.prefix_cache_lifecycle import (
    DESIGN_STEPS,
    CacheStats,
    KVCacheManager,
    Prompt,
    cold_kv,
    kv_stand_in,
    replay_design_example,
)


def step_results():
    manager, trace = replay_design_example()
    return manager, {e.step.time: (e.result, e.free_queue) for e in trace}


def test_the_design_page_example_allocates_the_blocks_that_the_page_names():
    _, times = step_results()

    admit_r0, queue = times[1]
    assert admit_r0.block_table == (0, 1, 2, 3) and admit_r0.cached == (0, 1, 2)
    assert queue == (4, 5, 6, 7, 8, 9)
    # Time 2: the first token fills block 3, which is cached; the next takes block 4.
    first, second = times[2][0]
    assert (first.block, first.cached, first.allocated) == (3, True, False)
    assert (second.block, second.allocated) == (4, True)
    # Time 3: only 2 blocks hit, because the third matches 2 of 4 tokens.
    admit_r1, queue = times[3]
    assert admit_r1.hit_blocks == (0, 1) and admit_r1.hit_tokens == 8
    assert admit_r1.new_blocks == (5, 6) and queue == (7, 8, 9)
    # Time 4: blocks 4, 3 and 2 join the queue in reverse; 2 and 3 stay cached.
    release_r0, queue = times[4]
    assert release_r0.freed == (4, 3, 2) and release_r0.cached_free == (3, 2)
    assert queue == (7, 8, 9, 4, 3, 2)
    assert times[5][1] == (7, 8, 9, 4, 3, 2, 6, 5, 1, 0)
    # Time 6: the hits 0, 1 and 2 leave the queue first; block 3 is evicted.
    admit_r2, queue = times[6]
    assert admit_r2.block_table == (0, 1, 2, 7, 8, 9, 4, 3)
    assert admit_r2.evicted == (3,) and admit_r2.hit_tokens == 12
    assert queue == (6, 5)


def test_the_lab_steps_release_request_2_and_evict_the_two_oldest_keys():
    manager, times = step_results()

    release_r2, queue = times[7]
    assert release_r2.order == (3, 4, 9, 8, 7, 2, 1, 0)
    assert queue == (6, 5, 3, 4, 9, 8, 7, 2, 1, 0)
    # Block 3 holds one token of request 2, so it has no key to keep.
    assert release_r2.cached_free == (4, 9, 8, 7, 2, 1, 0)
    assert times[8] == ((5, 4), queue)
    assert [step.from_page for step in DESIGN_STEPS] == [True] * 6 + [False] * 2
    _, trace = replay_design_example()
    assert trace[1].table("r0") == (0, 1, 2, 3, 4) and trace[3].table("r0") == ()
    assert trace[3].cached_free == (3, 2) and trace[7].cached_free == (9, 8, 7, 2, 1, 0)
    assert manager.stats() == CacheStats(
        requests=3,
        query_tokens=58,
        hit_tokens=20,
        computed_prefill_tokens=38,
        decode_tokens=2,
        evictions=3,
        duplicates=0,
        peak_used_blocks=8,
        peak_logical_blocks=9,
    )
    assert manager.stats().hit_rate == Fraction(10, 29)


def test_a_fully_cached_prompt_of_whole_blocks_computes_its_last_block_again():
    manager = KVCacheManager(8, 4)
    prompt = tuple(range(8))
    manager.admit("a", prompt)
    manager.finish("a")

    again = manager.admit("b", prompt)
    # The hit stops at prompt tokens - 1, rounded down to whole blocks.
    assert (again.hit_tokens, again.computed_tokens) == (4, 4)
    assert manager.pool.duplicates == 1
    manager.finish("b")
    longer = manager.admit("c", prompt + (9,))
    assert longer.hit_tokens == 8 and longer.computed_tokens == 1
    manager.check(content=True)


def test_a_decode_block_that_fills_is_a_hit_for_the_next_turn():
    manager = KVCacheManager(8, 2)
    manager.admit("turn-1", (1, 2, 3))
    for token in (4, 5):
        manager.decode("turn-1", token)
    manager.finish("turn-1")

    turn = manager.admit("turn-2", (1, 2, 3, 4, 5, 6, 7))
    # Tokens 4 and 5 came from decode; the block 3, 4 filled then and was keyed.
    assert turn.hit_tokens == 4 and turn.computed_tokens == 3
    manager.check(content=True)


def test_the_plan_counts_free_hits_because_a_touch_takes_them_from_the_queue():
    manager = KVCacheManager(4, 2)
    manager.admit("a", (1, 2, 3, 4, 5))
    manager.finish("a")

    plan = manager.plan((1, 2, 3, 4, 6))
    assert plan.hit_blocks == (0, 1) and plan.free_hits == 2
    assert (plan.new_blocks, plan.needed_free) == (1, 3)
    manager.admit("hold", (9,))
    held = manager.plan((1, 2, 3, 4, 6))
    assert held.hit_blocks == (0, 1) and held.needed_free == 3
    assert manager.pool.free_count() == 3


def test_refused_steps_leave_the_cache_unchanged():
    manager = KVCacheManager(3, 2)
    manager.admit("a", (1, 2, 3))
    before = (manager.pool.free_queue(), manager.stats())

    with pytest.raises(PrefixCacheError, match="needs 3 free blocks and 1 are free"):
        manager.admit("b", (4, 5, 6, 7, 8))
    with pytest.raises(PrefixCacheError, match="is live"):
        manager.admit("a", (4,))
    with pytest.raises(PrefixCacheError, match="bounded identifier"):
        manager.admit("bad id", (4,))
    with pytest.raises(PrefixCacheError, match="1 to"):
        manager.admit("c", ())
    with pytest.raises(PrefixCacheError, match="not live"):
        manager.decode("c", 4)
    with pytest.raises(PrefixCacheError, match="token"):
        manager.decode("a", -1)
    assert (manager.pool.free_queue(), manager.stats()) == before
    manager.decode("a", 4)
    manager.admit("d", (9,))
    with pytest.raises(PrefixCacheError, match="cannot allocate 1"):
        manager.decode("a", 5)
    manager.check(content=True)


def test_the_stand_in_chain_changes_when_any_earlier_token_changes():
    base = cold_kv((1, 2, 3, 4))

    assert base[0] == kv_stand_in(b"", 1) and len(base[0]) == 16
    assert cold_kv((0, 2, 3, 4))[3] != base[3]
    assert cold_kv((1, 2, 3, 4, 5))[:4] == base


def random_run(seed, steps=90):
    rng = random.Random(seed)
    size = rng.choice((1, 2, 3, 4))
    manager = KVCacheManager(rng.randint(4, 16), size)
    prefixes = [
        tuple(rng.randrange(4) for _ in range(rng.randint(1, 3 * size)))
        for _ in range(3)
    ]
    evictions = []
    for counter in range(steps):
        live = manager.live()
        in_use = {block for name in live for block in manager.block_table(name)}
        operation = rng.choice(
            ("admit", "admit", "decode", "decode", "finish", "evict")
        )
        evicted = ()
        if operation == "admit":
            suffix = tuple(rng.randrange(4) for _ in range(rng.randint(0, 2 * size)))
            prompt = rng.choice(prefixes) + suffix
            if manager.plan(prompt).needed_free <= manager.pool.free_count():
                admission = manager.admit(f"r{counter}", prompt)
                evicted = admission.evicted
                assert admission.hit_tokens + admission.computed_tokens == len(prompt)
            else:
                before = (manager.pool.free_queue(), manager.stats())
                with pytest.raises(PrefixCacheError, match="free blocks"):
                    manager.admit(f"r{counter}", prompt)
                assert (manager.pool.free_queue(), manager.stats()) == before
        elif operation == "decode" and live:
            name = rng.choice(live)
            if len(manager.tokens(name)) % size or manager.pool.free_count():
                evicted = manager.decode(name, rng.randrange(4)).evicted
        elif operation == "finish" and live:
            manager.finish(rng.choice(live))
        elif operation == "evict":
            evicted = manager.evict(rng.randint(0, 3))
        # Eviction never removes a block in use.
        assert not set(evicted) & in_use
        evictions.extend(evicted)
        # Every invariant holds, and every request reads cold-run KV.
        manager.check(content=True)
    return manager, evictions


@pytest.mark.parametrize("seed", range(60))
def test_random_admit_decode_finish_and_evict_steps_keep_every_invariant(seed):
    manager, evictions = random_run(seed)
    stats = manager.stats()

    assert stats.evictions == len(evictions)
    assert stats.hit_tokens + stats.computed_prefill_tokens == stats.query_tokens


def test_the_random_runs_reach_hits_evictions_and_duplicates():
    totals = [random_run(seed)[0].stats() for seed in range(60)]

    assert sum(stats.hit_tokens for stats in totals) > 0
    assert sum(stats.evictions for stats in totals) > 0
    assert sum(stats.duplicates for stats in totals) > 0


def test_a_hit_never_changes_the_kv_content_that_a_request_reads():
    rng = random.Random(87)
    system = tuple(rng.randrange(50) for _ in range(23))
    manager = KVCacheManager(64, 4)
    for index in range(12):
        # A distinct first suffix token keeps the sixth block from hitting.
        suffix = (1000 + index,) + tuple(rng.randrange(50) for _ in range(9))
        prompt = system + suffix[: rng.randint(1, 9)]
        admission = manager.admit(f"q{index}", prompt)
        assert manager.kv_content(f"q{index}") == cold_kv(prompt)
        assert admission.hit_tokens == (20 if index else 0)
        for _ in range(rng.randint(1, 6)):
            manager.decode(f"q{index}", rng.randrange(50))
        tokens = manager.tokens(f"q{index}")
        assert manager.kv_content(f"q{index}") == cold_kv(tokens)
        if index % 3 == 2:
            manager.finish(f"q{index - 1}")
    assert manager.stats().hit_tokens == 11 * 20


def test_the_content_check_catches_a_key_that_forgets_its_parent(monkeypatch):
    original = prefix_cache_blocks._key
    monkeypatch.setattr(
        prefix_cache_blocks, "_key", lambda parent, tokens: original(None, tokens)
    )
    manager = KVCacheManager(8, 4)
    manager.admit("a", (1, 2, 3, 4, 5, 6, 7, 8, 9))

    # Block 5 to 8 of "a" matches the first block of "b" by tokens alone.
    wrong = manager.admit("b", (5, 6, 7, 8, 0))
    assert wrong.hit_tokens == 4
    with pytest.raises(PrefixCacheError, match="differs from a cold run"):
        manager.check(content=True)


def test_eviction_counts_are_bounded_like_the_pool():
    manager = KVCacheManager(2, 2)

    assert manager.evict(MAX_BLOCKS) == ()
    with pytest.raises(PrefixCacheError):
        manager.evict(MAX_BLOCKS + 1)


def test_a_checked_prompt_keeps_its_keys_for_one_block_size():
    prompt = Prompt((1, 2, 3, 4, 5), 2)
    manager = KVCacheManager(8, 2)

    assert prompt.keys == prefix_keys((1, 2, 3, 4, 5), 2)
    assert manager.plan(prompt) == manager.plan((1, 2, 3, 4, 5))
    assert manager.admit("a", prompt).computed_tokens == 5
    with pytest.raises(PrefixCacheError, match="another block size"):
        KVCacheManager(8, 4).plan(prompt)
    with pytest.raises(PrefixCacheError, match="1 to"):
        Prompt((), 2)
