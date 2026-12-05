"""Tests of the radix tree prefix cache: unit cases and seeded property runs."""

import random

import pytest

from ai_journey.prefix_cache_lifecycle import cold_kv
from ai_journey.radix_cache_tree import (
    EXAMPLE_CAPACITY,
    EXAMPLE_STEPS,
    RadixCacheError,
    RadixCacheManager,
    RadixTree,
    edge_text,
    replay_example,
)


def state(manager):
    """Everything that a refused or read-only step must leave as it was."""

    tree = manager.tree
    return (
        tree.render(),
        tree.content(),
        tree.clock,
        tree.refs(),
        tree.free_tokens(),
        tree.protected_tokens(),
        tree.private_tokens(),
        manager.stats(),
        {name: manager.kv_content(name) for name in manager.live()},
    )


def stamps(tree):
    return {node_id: node.stamp for node_id, node in tree._nodes.items()}


def test_a_match_that_ends_inside_an_edge_splits_the_node_and_keeps_its_content():
    tree = RadixTree(64)
    tokens = (1, 2, 3, 4, 5, 6)
    tree.reserve(6)
    tree.insert(tokens, cold_kv(tokens), 6)
    before = tree.content()

    match = tree.match((1, 2, 3, 9))

    assert (match.tokens, match.kv) == (3, cold_kv(tokens)[:3])
    assert [(s.upper, s.lower) for s in match.splits] == [((1, 2, 3), (4, 5, 6))]
    assert tree.render() == "1-3{4-6}" and tree.node_count() == 2
    assert tree.content() == before
    tree.check(content=True)


def test_a_hit_stops_one_token_short_of_a_fully_cached_prompt():
    manager = RadixCacheManager(64)
    prompt = tuple(range(1, 11))
    manager.admit("a", prompt)
    manager.decode("a", 11)
    manager.finish("a")

    plan = manager.plan(prompt)
    admitted = manager.admit("b", prompt)

    assert (plan.hit_tokens, plan.computed_tokens) == (9, 1)
    assert (admitted.hit_tokens, admitted.computed_tokens) == (9, 1)
    assert manager.plan((5,)).hit_tokens == 0
    released = manager.finish("b")
    # The tree already holds token 10, so the computed copy is freed.
    assert (released.inserted_tokens, released.duplicate_tokens) == (0, 1)
    manager.check(content=True)


def test_eviction_takes_the_lru_leaf_first_and_never_a_held_node():
    manager = RadixCacheManager(64)
    for name, prompt in (("a", (1, 2, 3)), ("b", (7, 8, 9)), ("c", (4, 5, 6))):
        manager.admit(name, prompt)
        manager.finish(name)
    manager.admit("d", (7, 8, 9, 10))

    assert manager.tree.render() == "1-3 4-6 7-9@1"
    assert manager.evict(1) == ((1, 2, 3),)
    assert manager.evict(100) == ((4, 5, 6),)
    assert manager.tree.render() == "7-9@1"
    manager.check(content=True)


def test_a_parent_that_loses_its_last_child_becomes_a_leaf_and_goes_next():
    manager = RadixCacheManager(64)
    manager.admit("a", (1, 2, 3, 4))
    manager.finish("a")
    manager.admit("b", (1, 2, 3, 4, 5, 6, 7))
    manager.finish("b")
    manager.admit("c", (9, 9))
    manager.finish("c")

    # 9-9 is the newest leaf, so 5-7 goes first and then its parent 1-4.
    assert manager.tree.render() == "1-4{5-7} 9,9"
    assert manager.evict(4) == ((5, 6, 7), (1, 2, 3, 4))
    assert manager.tree.render() == "9,9"


def test_a_whole_leaf_goes_even_when_one_token_is_needed():
    manager = RadixCacheManager(12)
    manager.admit("a", tuple(range(1, 11)))
    manager.finish("a")
    admitted = manager.admit("b", (20, 21, 22))

    assert admitted.evicted == (tuple(range(1, 11)),)
    assert manager.tree.free_tokens() == 9
    manager.check(content=True)


def test_the_prefill_rule_shares_a_prompt_in_the_same_step_and_finish_does_not():
    prompt = tuple(range(1, 9))
    hits = {}
    for rule in ("finish", "prefill"):
        manager = RadixCacheManager(64, rule)
        manager.admit("a", prompt + (100,))
        hits[rule] = manager.admit("b", prompt + (200,)).hit_tokens
        manager.check(content=True)

    assert hits == {"finish": 0, "prefill": 8}


def test_peek_and_plan_change_nothing_and_match_only_splits_and_stamps():
    manager = RadixCacheManager(64)
    manager.admit("a", (1, 2, 3, 4, 5))
    manager.finish("a")
    before, marks = state(manager), stamps(manager.tree)

    assert manager.tree.peek((1, 2, 3, 9)).tokens == 3
    assert manager.plan((1, 2, 3, 4, 5, 6)).hit_tokens == 5
    assert (state(manager), stamps(manager.tree)) == (before, marks)
    manager.tree.match((1, 2, 3, 9))
    assert manager.tree.content() == before[1]
    assert manager.tree.render() == "1-3{4-5}"


@pytest.mark.parametrize(
    ("step", "message"),
    (
        (lambda m: m.admit("big", tuple(range(100, 140))), "admission needs"),
        (lambda m: m.admit("a", (1, 2)), "is live"),
        (lambda m: m.admit("bad id", (1, 2)), "request_id"),
        (lambda m: m.admit("x", ()), "at least one token"),
        (lambda m: m.admit("x", [1, 2]), "tuple of at most"),
        (lambda m: m.admit("x", (True, 2)), "tuple of at most"),
        (lambda m: m.decode("none", 1), "not live"),
        (lambda m: m.decode("a", -1), "token"),
        (lambda m: m.finish("none"), "not live"),
        (lambda m: m.tree.unlock(0) or m.tree.unlock(99), "node_id"),
        (lambda m: m.tree.insert((1,), (b"x",), 5), "held"),
        (lambda m: m.tree.reserve(10**9), "count"),
        (lambda m: m.evict(-1), "count"),
    ),
)
def test_a_refused_step_raises_and_changes_nothing(step, message):
    manager = RadixCacheManager(32)
    manager.admit("a", (1, 2, 3, 4))
    manager.decode("a", 5)
    before = state(manager)

    with pytest.raises(RadixCacheError, match=message):
        step(manager)
    assert state(manager) == before
    manager.check(content=True)


def test_an_insert_with_other_kv_for_cached_tokens_is_refused():
    tree = RadixTree(16)
    tree.reserve(3)
    tree.insert((1, 2, 3), cold_kv((1, 2, 3)), 3)
    tree.reserve(3)

    with pytest.raises(RadixCacheError, match="other KV"):
        tree.insert((1, 2, 3), cold_kv((1, 2, 4)), 3)
    with pytest.raises(RadixCacheError, match="did not hold"):
        tree.insert((1, 2, 3, 4, 5, 6, 7), cold_kv((1, 2, 3, 4, 5, 6, 7)), 3)


@pytest.mark.parametrize(
    ("corrupt", "message"),
    (
        (lambda t, n: setattr(n, "refs", n.refs + 1), "its count is not"),
        (lambda t, n: setattr(n, "kv", (b"0" * 16,) + n.kv[1:]), "cold run"),
        (lambda t, n: setattr(n, "stamp", t.clock + 1), "stamp"),
        (lambda t, n: setattr(t, "_private", t._private + 1), "peak|private"),
    ),
)
def test_the_checks_catch_a_corrupted_tree(corrupt, message):
    manager = RadixCacheManager(32)
    manager.admit("a", (1, 2, 3, 4))
    manager.finish("a")
    manager.admit("b", (1, 2, 3, 4, 5, 6))
    tree = manager.tree
    node = next(n for n in tree._nodes.values() if n.tokens == (5, 6) or n.refs)

    corrupt(tree, node)
    with pytest.raises(RadixCacheError, match=message):
        manager.check(content=True)


def test_edge_text_writes_runs_of_ids():
    assert edge_text((1, 2, 3, 11, 12, 7)) == "1-3,11-12,7"
    assert edge_text((5,)) == "5"
    with pytest.raises(RadixCacheError):
        edge_text(())


def test_the_worked_example_shows_each_stated_step():
    manager, trace = replay_example()
    by_time = {entry.step.time: entry for entry in trace}

    assert len(trace) == len(EXAMPLE_STEPS) == 16
    assert manager.tree.capacity == EXAMPLE_CAPACITY
    assert by_time[3].tree == "1-6,11-14"
    assert by_time[4].result.hit_tokens == 10
    split = by_time[7].result.splits
    assert [(edge_text(s.upper), edge_text(s.lower)) for s in split] == [
        ("1-6", "11-14")
    ]
    assert by_time[8].result.evicted == ((21, 22, 23, 24),)
    assert by_time[8].tree == "1-6@1{11-14}"
    assert by_time[10].result[0].evicted == ((11, 12, 13, 14),)
    assert by_time[12].tree == "1-6{31-34} 41-50"
    assert (by_time[13].result.hit_tokens, by_time[13].result.prompt_tokens) == (9, 10)
    assert by_time[15].result.duplicate_tokens == 1
    assert by_time[16].result == (tuple(range(41, 51)),)
    stats = manager.stats()
    assert (stats.hit_tokens, stats.query_tokens, stats.splits) == (25, 46, 2)
    assert (stats.evicted_nodes, stats.evicted_tokens) == (3, 18)


# Seeded property runs: small vocabularies force shared prefixes and splits.


def prompt_from(rng, bases):
    base = rng.choice(bases)
    prompt = base[: rng.randint(0, len(base))] + tuple(
        rng.randint(1, 3) for _ in range(rng.randint(0, 4))
    )
    return prompt or (rng.randint(1, 3),)


def locked_paths(manager):
    tree = manager.tree
    return {
        name: (tree.path(request.node_id), tree.ancestors(request.node_id))
        for name, request in manager._live.items()
    }


def random_run(seed, steps=80):
    rng = random.Random(seed)
    manager = RadixCacheManager(rng.randint(12, 40), rng.choice(("finish", "prefill")))
    tree = manager.tree
    bases = [
        tuple(rng.randint(1, 3) for _ in range(rng.randint(3, 9))) for _ in range(4)
    ]
    made = 0
    for _ in range(steps):
        operation = rng.choice(
            ("admit", "admit", "decode", "decode", "finish", "match", "peek", "evict")
        )
        live = manager.live()
        before = state(manager)
        if operation == "admit":
            prompt = prompt_from(rng, bases)
            plan = manager.plan(prompt)
            name = f"q{made}"
            if plan.computed_tokens <= manager.available_tokens(plan):
                admitted = manager.admit(name, prompt)
                made += 1
                assert admitted.hit_tokens == plan.hit_tokens <= len(prompt) - 1
            else:
                with pytest.raises(RadixCacheError, match="admission needs"):
                    manager.admit(name, prompt)
                assert state(manager) == before
        elif operation == "decode" and live:
            name = rng.choice(live)
            if tree.free_tokens() + tree.evictable_tokens() >= 1:
                manager.decode(name, rng.randint(1, 3))
            else:
                with pytest.raises(RadixCacheError, match="cannot reserve"):
                    manager.decode(name, 1)
                assert state(manager) == before
        elif operation == "finish" and live:
            manager.finish(rng.choice(live))
        elif operation == "match":
            paths = locked_paths(manager)
            tree.match(prompt_from(rng, bases))
            # A match never changes cached content or what a request holds.
            assert tree.content() == before[1]
            assert {k: v[0] for k, v in locked_paths(manager).items()} == {
                k: v[0] for k, v in paths.items()
            }
        elif operation == "peek":
            marks = stamps(tree)
            tree.peek(prompt_from(rng, bases))
            assert (state(manager), stamps(tree)) == (before, marks)
        elif operation == "evict":
            paths = locked_paths(manager)
            evicted = manager.evict(rng.randint(0, 12))
            # Eviction never removes a node that a running request holds.
            assert locked_paths(manager) == paths
            assert (
                sum(map(len, evicted)) == tree.evicted_tokens - before[7].evicted_tokens
            )
        manager.check(content=True)
    for name in manager.live():
        manager.finish(name)
    manager.check(content=True)
    assert tree.protected_tokens() == tree.private_tokens() == 0
    return manager


@pytest.mark.parametrize("seed", range(120))
def test_a_random_run_of_every_operation_keeps_every_invariant(seed):
    random_run(seed)


def test_the_random_runs_reach_every_kind_of_event():
    totals = {"splits": 0, "evicted_nodes": 0, "duplicate_tokens": 0, "hits": 0}
    for seed in range(120):
        stats = random_run(seed).stats()
        totals["splits"] += stats.splits
        totals["evicted_nodes"] += stats.evicted_nodes
        totals["duplicate_tokens"] += stats.duplicate_tokens
        totals["hits"] += stats.hit_tokens
    assert all(value > 50 for value in totals.values()), totals
