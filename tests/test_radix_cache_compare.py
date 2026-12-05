"""Tests of the comparison with the Day 87 block cache: the cases and the grid."""

from pathlib import Path

import pytest

from ai_journey.prefix_cache_config import load_config
from ai_journey.prefix_cache_workload import RequestSpec, cold_kv_sha256, run_grid
from ai_journey.radix_cache_compare import (
    CASE_SIDES,
    CASES,
    DifferenceCase,
    case_mappings,
    compare_runs,
    grid_sides,
    workload_mapping,
)
from ai_journey.radix_cache_tree import RadixCacheError

ROOT = Path(__file__).resolve().parents[1]
GRID = load_config(ROOT / "config/day-87-prefix-cache.json").grid


@pytest.fixture(scope="module")
def runs():
    return compare_runs(GRID)


def hits(case):
    return {side["cache"]: side["hit_tokens"] for side in case["sides"]}


def test_each_case_shows_the_difference_that_it_names():
    cases = {case["name"]: case for case in case_mappings()}

    assert [case.name for case in CASES] == list(cases)
    assert CASE_SIDES == ("block-4", "radix-finish", "radix-prefill")
    # A prefix of 6 shared tokens ends inside the second block of 4.
    assert hits(cases["prefix-ends-inside-a-block"]) == {
        "block-4": [0, 4],
        "radix-finish": [0, 6],
        "radix-prefill": [0, 6],
    }
    # A 16-token prompt cached in full: 15 tokens, or 12 in whole blocks.
    assert hits(cases["fully-cached-prompt"]) == {
        "block-4": [0, 12],
        "radix-finish": [0, 15],
        "radix-prefill": [0, 15],
    }
    # Token 9 sat in a partial block, so only the radix cache keeps it.
    assert hits(cases["partial-last-block"]) == {
        "block-4": [0, 8],
        "radix-finish": [0, 9],
        "radix-prefill": [0, 9],
    }
    # Two requests in one step: only a cache that keys after prefill shares.
    assert hits(cases["same-step-sharing"]) == {
        "block-4": [0, 8],
        "radix-finish": [0, 0],
        "radix-prefill": [0, 8],
    }
    leaf = cases["whole-leaf-eviction"]
    assert hits(leaf) == {
        "block-4": [0, 0, 16],
        "radix-finish": [0, 0, 0],
        "radix-prefill": [0, 0, 19],
    }
    evicted = {side["cache"]: side["evicted_tokens"] for side in leaf["sides"]}
    assert evicted == {"block-4": 8, "radix-finish": 24, "radix-prefill": 4}
    for case in cases.values():
        assert all(side["kv_matches_cold_run"] for side in case["sides"])


def test_the_grid_serves_the_same_requests_on_every_side_and_budget(runs):
    sides = grid_sides(GRID.block_sizes)
    assert sides == ("block-16", "block-64", "radix-finish", "radix-prefill")
    assert len(runs) == len(GRID.workloads) * len(GRID.cache_tokens) * len(sides)
    cold = {item["name"]: item["cold_kv_sha256"] for item in workload_mapping(GRID)}
    for record in runs:
        same = [
            other
            for other in runs
            if (other.workload, other.cache_tokens)
            == (record.workload, record.cache_tokens)
        ]
        assert [other.cache for other in same] == list(sides)
        assert {other.counts["prompt_tokens"] for other in same} == {
            record.counts["prompt_tokens"]
        }
        assert record.kv_sha256 == cold[record.workload]
        assert record.order == "fcfs" and record.max_running == GRID.max_running
        assert record.counts["peak_cached_tokens"] <= record.cache_tokens


def test_the_block_rows_are_the_day_87_runs(runs):
    day87 = {
        (item.workload, f"block-{item.block_size}", item.cache_tokens): item
        for item in run_grid(GRID)
    }
    for record in runs:
        item = day87.get((record.workload, record.cache, record.cache_tokens))
        if item is None:
            assert record.cache.startswith("radix-")
            continue
        assert record.counts["hit_tokens"] == item.stats.hit_tokens
        assert record.counts["peak_used_slots"] == item.to_mapping()["peak_used_tokens"]
        assert record.admission_waits == item.admission_waits


def test_the_workload_rows_describe_the_day_87_requests():
    rows = workload_mapping(GRID)
    for row, workload in zip(rows, GRID.workloads):
        requests = workload.build(GRID.seed, GRID.vocab_size)
        assert row["name"] == workload.name
        assert row["requests"] == len(requests)
        assert row["cold_kv_sha256"] == cold_kv_sha256(requests)


def test_a_bad_case_is_refused():
    spec = RequestSpec("r1", (1, 2), (3,), None)
    with pytest.raises(RadixCacheError, match="whole blocks"):
        DifferenceCase("odd", 30, 1, (spec,))
    with pytest.raises(RadixCacheError, match="nonempty tuple"):
        DifferenceCase("empty", 32, 1, ())
    with pytest.raises(RadixCacheError, match="max_running"):
        DifferenceCase("wide", 32, 0, (spec,))
    with pytest.raises(RadixCacheError, match="CacheGrid"):
        compare_runs(GRID.to_mapping())
