"""Tests of the run loop: Day 87 equivalence, both sides and both orders."""

from pathlib import Path

import pytest

from ai_journey.prefix_cache_config import load_config
from ai_journey.prefix_cache_workload import (
    RequestSpec,
    cold_kv_sha256,
    run_workload,
)
from ai_journey.radix_cache_runs import (
    BlockSide,
    RadixSide,
    make_side,
    run_requests,
    run_workload_on,
)
from ai_journey.radix_cache_tree import RadixCacheError, RadixCacheManager

ROOT = Path(__file__).resolve().parents[1]
DAY87 = load_config(ROOT / "config/day-87-prefix-cache.json")
GRID = DAY87.grid
WORKLOADS = {
    item.name: item.build(GRID.seed, GRID.vocab_size) for item in GRID.workloads
}


@pytest.mark.parametrize("name", sorted(WORKLOADS))
def test_fcfs_on_the_block_side_gives_every_count_of_the_day_87_run(name):
    requests = WORKLOADS[name]
    for size in GRID.block_sizes:
        for tokens in GRID.cache_tokens:
            day87 = run_workload(
                requests,
                workload=name,
                block_size=size,
                cache_tokens=tokens,
                max_running=GRID.max_running,
            )
            side = BlockSide(tokens, size)
            mine = run_requests(
                requests,
                side,
                workload=name,
                order="fcfs",
                max_running=GRID.max_running,
            )
            stats = day87.stats
            assert (mine.steps, mine.admission_waits) == (
                day87.steps,
                day87.admission_waits,
            )
            assert dict(mine.counts) | {"peak_cached_tokens": 0} == {
                "prompt_tokens": stats.query_tokens,
                "hit_tokens": stats.hit_tokens,
                "computed_prefill_tokens": stats.computed_prefill_tokens,
                "decode_tokens": stats.decode_tokens,
                "peak_used_slots": stats.peak_used_blocks * size,
                "peak_cached_tokens": 0,
                "evictions": stats.evictions,
                "evicted_tokens": stats.evictions * size,
                "duplicates": stats.duplicates,
                "splits": 0,
            }
            assert side.manager.stats() == stats
            assert mine.kv_sha256 == day87.kv_sha256 == cold_kv_sha256(requests)


class CheckedBlockSide(BlockSide):
    """A block side that scans the pool after each step of a run."""

    def _peak(self):
        super()._peak()
        assert self._resident == self.scan_resident()

    def finish(self, request_id):
        digest = super().finish(request_id)
        assert self._resident == self.scan_resident()
        return digest


@pytest.mark.parametrize("size", (16, 64))
def test_the_block_side_counts_cached_tokens_as_a_scan_of_the_pool_does(size):
    requests = WORKLOADS["multi-turn-chat"][:20]
    side = CheckedBlockSide(2048, size)
    record = run_requests(
        requests, side, workload="multi-turn-chat", order="fcfs", max_running=4
    )

    assert record.counts["evictions"] > 0
    assert 0 < record.counts["peak_cached_tokens"] <= 2048


@pytest.mark.parametrize("rule", ("finish", "prefill"))
@pytest.mark.parametrize("order", ("fcfs", "lspf"))
def test_every_radix_run_reads_the_kv_of_a_run_with_no_cache(rule, order):
    for name, requests in WORKLOADS.items():
        for tokens in (GRID.cache_tokens[0], GRID.cache_tokens[-1]):
            record = run_workload_on(
                requests,
                workload=name,
                cache=f"radix-{rule}",
                cache_tokens=tokens,
                order=order,
                max_running=GRID.max_running,
            )
            counts = record.counts
            assert record.kv_sha256 == cold_kv_sha256(requests)
            assert counts["peak_cached_tokens"] <= tokens
            assert counts["peak_used_slots"] <= counts["peak_cached_tokens"]
            assert (
                counts["hit_tokens"] + counts["computed_prefill_tokens"]
                == (counts["prompt_tokens"])
            )


def spec(name, prompt, output=(900,), after=None):
    return RequestSpec(name, tuple(prompt), tuple(output), after)


def admissions(requests, side, order, max_running=1):
    found = []
    admit = side.admit

    def record(item):
        found.append(item.request_id)
        admit(item)

    side.admit = record
    run_requests(requests, side, workload="lab", order=order, max_running=max_running)
    return found


def test_lspf_takes_the_longest_hit_first_and_keeps_arrival_order_on_a_tie():
    shared = tuple(range(1, 21))
    requests = (
        spec("a", shared + (30,)),
        spec("b", (50, 51, 52)),
        spec("c", (60, 61, 62)),
        spec("d", shared + (31,)),
        spec("e", shared[:10] + (32,)),
    )

    assert admissions(requests, RadixSide(256, "finish"), "fcfs") == list("abcde")
    # After a, d hits 20 tokens and e hits 10; b and c tie at 0.
    assert admissions(requests, RadixSide(256, "finish"), "lspf") == list("adebc")


def test_a_chat_turn_waits_from_the_step_after_its_previous_turn_finishes():
    requests = (
        spec("t0", (1, 2, 3), (4, 5)),
        spec("x", (9, 9, 9), (8, 8, 8)),
        spec("t1", (1, 2, 3, 4, 5, 6), (7,), after="t0"),
    )
    record = run_requests(
        requests,
        RadixSide(64, "finish"),
        workload="lab",
        order="fcfs",
        max_running=1,
    )

    # t0 runs in steps 0-1 and x in steps 2-4, so t1 may start at 2 and starts at 5.
    assert (record.steps, record.max_wait_steps, record.total_wait_steps) == (6, 3, 5)
    assert record.counts["hit_tokens"] == 5


def test_a_tight_radix_cache_waits_instead_of_running_out_of_slots():
    requests = tuple(
        spec(f"r{i}", tuple(range(100 * i, 100 * i + 30)), tuple(range(5)))
        for i in range(6)
    )
    record = run_requests(
        requests, RadixSide(70, "finish"), workload="lab", order="fcfs", max_running=4
    )

    assert record.admission_waits > 0
    assert record.counts["peak_cached_tokens"] <= 70
    assert record.counts["evictions"] > 0


def test_bad_sides_orders_and_requests_are_refused():
    with pytest.raises(RadixCacheError, match="cache kind"):
        make_side("paged-16", 64)
    with pytest.raises(RadixCacheError, match="block size"):
        make_side("block-016", 64)
    with pytest.raises(RadixCacheError, match="insert_rule"):
        make_side("radix-decode", 64)
    with pytest.raises(RadixCacheError, match="whole blocks"):
        BlockSide(100, 16)
    requests = (spec("a", (1, 2)),)
    with pytest.raises(RadixCacheError, match="order"):
        run_requests(
            requests, RadixSide(8, "finish"), workload="w", order="sjf", max_running=1
        )
    with pytest.raises(RadixCacheError, match="side"):
        run_requests(
            requests, RadixCacheManager(8), workload="w", order="fcfs", max_running=1
        )
    with pytest.raises(RadixCacheError, match="stuck"):
        run_requests(
            (spec("big", range(20)),),
            RadixSide(8, "finish"),
            workload="w",
            order="fcfs",
            max_running=1,
        )
