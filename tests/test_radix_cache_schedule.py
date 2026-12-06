"""Tests of cache-aware scheduling: Theorem 3.1, starvation and the cost model."""

from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.prefix_cache_config import load_config
from ai_journey.prefix_cache_workload import cold_kv_sha256
from ai_journey.radix_cache_compare import compare_runs
from ai_journey.radix_cache_schedule import (
    STARVATION_HOT,
    STARVATION_OUTPUT,
    THEOREM_FANOUT,
    TokenCosts,
    schedule_runs,
    starvation_mapping,
    starvation_requests,
    theorem_mapping,
    theorem_requests,
    throughput_mapping,
    tree_edge_tokens,
)
from ai_journey.radix_cache_tree import RadixCacheError

ROOT = Path(__file__).resolve().parents[1]
GRID = load_config(ROOT / "config/day-87-prefix-cache.json").grid
COSTS = TokenCosts(Fraction(50), Fraction(500))


@pytest.fixture(scope="module")
def runs():
    return schedule_runs(GRID)


def test_the_longest_shared_prefix_first_order_reaches_the_theorem_bound():
    theorem = theorem_mapping()
    rows = {row["order"]: row for row in theorem["orders"]}
    a, b, c = THEOREM_FANOUT

    assert theorem["requests"] == a * b * c == len(theorem_requests())
    assert theorem["cache_tokens"] == max(s.total_tokens for s in theorem_requests())
    assert theorem["edge_tokens_bound"] == 3 * 16 + 9 * 8 + 18 * 4
    assert rows["lspf"]["computed_prefill_tokens"] == theorem["edge_tokens_bound"]
    assert rows["lspf"]["reaches_bound"] and not rows["fcfs"]["reaches_bound"]
    assert rows["fcfs"]["computed_prefill_tokens"] > theorem["edge_tokens_bound"]
    assert rows["lspf"]["hit_rate"] == theorem["optimal_hit_rate"]
    # The arrival order is a fixed shuffle, not the depth-first order.
    assert theorem["arrival_order"] != sorted(theorem["arrival_order"])


def test_tree_edge_tokens_counts_each_distinct_prefix_once():
    assert tree_edge_tokens(((1, 2, 3), (1, 2, 4), (5,))) == 5
    assert tree_edge_tokens(((1, 2), (1, 2))) == 2
    assert tree_edge_tokens(()) == 0


def test_the_cold_request_waits_for_every_hot_request_in_the_cache_aware_order():
    rows = starvation_mapping()
    by_key = {(row["hot_requests"], row["order"]): row for row in rows}

    assert len(rows) == 2 * len(STARVATION_HOT)
    for hot in STARVATION_HOT:
        fcfs, lspf = by_key[(hot, "fcfs")], by_key[(hot, "lspf")]
        assert fcfs["cold_wait_steps"] == STARVATION_OUTPUT
        assert lspf["cold_wait_steps"] == STARVATION_OUTPUT * hot
        # The order saves one prefill of the shared prefix and costs the wait.
        assert lspf["hit_tokens"] - fcfs["hit_tokens"] == 64
        assert fcfs["steps"] == lspf["steps"]
    requests = starvation_requests(3)
    assert [spec.request_id for spec in requests] == [
        "hot-00",
        "cold",
        "hot-01",
        "hot-02",
    ]


def test_the_cost_model_prices_prefill_and_decode_tokens():
    assert COSTS.seconds(1000, 100) == Fraction(1, 10)
    assert COSTS.seconds(0, 1) == Fraction(1, 2000)
    for bad in (
        lambda: TokenCosts(Fraction(0), Fraction(1)),
        lambda: TokenCosts(50, Fraction(1)),
        lambda: TokenCosts(Fraction(1), Fraction(10**7)),
        lambda: COSTS.seconds(10, 0),
        lambda: COSTS.seconds(1.0, 1),
    ):
        with pytest.raises(RadixCacheError):
            bad()


def test_each_schedule_run_has_a_time_and_a_throughput(runs):
    record = runs[0]
    row = throughput_mapping(record, COSTS)
    counts = record.counts
    seconds = COSTS.seconds(counts["computed_prefill_tokens"], counts["decode_tokens"])

    assert row["simulated_seconds"]["numerator"] == seconds.numerator
    rate = Fraction(
        row["output_tokens_per_simulated_second"]["numerator"],
        row["output_tokens_per_simulated_second"]["denominator"],
    )
    assert rate == counts["decode_tokens"] / seconds


def test_the_schedule_grid_runs_both_rules_in_both_orders(runs):
    assert len(runs) == len(GRID.workloads) * len(GRID.cache_tokens) * 2 * 2
    compare = {
        (r.workload, r.cache, r.cache_tokens): r
        for r in compare_runs(GRID)
        if r.cache.startswith("radix-")
    }
    requests = {
        item.name: item.build(GRID.seed, GRID.vocab_size) for item in GRID.workloads
    }
    for record in runs:
        assert record.kv_sha256 == cold_kv_sha256(requests[record.workload])
        if record.order == "fcfs":
            twin = compare[(record.workload, record.cache, record.cache_tokens)]
            assert record.to_mapping() == twin.to_mapping()


def test_the_cache_aware_order_helps_tight_caches_and_can_hurt(runs):
    by_key = {(r.workload, r.cache, r.cache_tokens, r.order): r for r in runs}

    def hit(workload, cache, tokens, order):
        return by_key[(workload, cache, tokens, order)].counts["hit_tokens"]

    # Multi-turn chat at 4096 tokens: the order nearly triples the hits ...
    assert hit("multi-turn-chat", "radix-finish", 4096, "lspf") > 2.5 * hit(
        "multi-turn-chat", "radix-finish", 4096, "fcfs"
    )
    # ... and its longest wait grows.
    chat = [
        by_key[("multi-turn-chat", "radix-finish", 4096, order)]
        for order in ("fcfs", "lspf")
    ]
    assert chat[1].max_wait_steps > chat[0].max_wait_steps
    # A shared system prompt gives every request the same match: no change.
    for tokens in GRID.cache_tokens:
        for cache in ("radix-finish", "radix-prefill"):
            a, b = (
                by_key[("shared-system-prompt", cache, tokens, order)]
                for order in ("fcfs", "lspf")
            )
            assert a.to_mapping() | {"order": "lspf"} == b.to_mapping()
    # With the paper's insert rule, few-shot at 8192 tokens loses hits.
    assert hit("few-shot", "radix-finish", 8192, "lspf") < hit(
        "few-shot", "radix-finish", 8192, "fcfs"
    )
