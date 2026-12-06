"""The radix tree keeps exact prefixes, stamps paths and cuts the oldest leaf.

A slow model of the same rules, one prefix for each cached token, checks the
tree on seeded random operations. The model knows nothing about edges, so
it shows that the splits and cuts of the tree never change what it holds.
"""

import random

import pytest

from ai_journey.radix_serve_config import RadixServeError
from ai_journey.radix_serve_tree import (
    LengthPayloads,
    RadixTree,
    TuplePayloads,
)


def tokens_of(tokens):
    """A source that hands the tree the tokens themselves as their payload."""

    return lambda start, stop: tuple(tokens[start:stop])


def cached_prefixes(tree):
    found = set()
    for node in tree.nodes():
        path, parent = [], node.parent
        while parent is not tree.root:
            path[:0] = parent.tokens
            parent = parent.parent
        for stop in range(1, len(node.tokens) + 1):
            found.add(tuple(path) + node.tokens[:stop])
    return found


class TokenModel:
    """The same rules with one stamp for each cached prefix and no edges."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.stamps = {}
        self.clock = 0
        self.evicted = 0

    def longest(self, tokens):
        count = 0
        while count < len(tokens) and tuple(tokens[: count + 1]) in self.stamps:
            count += 1
        return count

    def match(self, tokens):
        self.clock += 1
        count = self.longest(tokens)
        for stop in range(1, count + 1):
            self.stamps[tuple(tokens[:stop])] = self.clock
        return count

    def insert(self, tokens):
        self.clock += 1
        added = sum(
            1 for stop in range(1, len(tokens) + 1) if tokens[:stop] not in self.stamps
        )
        for stop in range(1, len(tokens) + 1):
            self.stamps[tuple(tokens[:stop])] = self.clock
        while len(self.stamps) > self.capacity:
            leaves = [
                key
                for key in self.stamps
                if not any(
                    len(other) == len(key) + 1 and other[:-1] == key
                    for other in self.stamps
                )
            ]
            oldest = min(leaves, key=lambda key: self.stamps[key])
            assert [self.stamps[key] for key in leaves].count(self.stamps[oldest]) == 1
            del self.stamps[oldest]
            self.evicted += 1
        return added


def test_a_match_returns_the_payload_of_each_edge_in_token_order():
    tree = RadixTree(64, TuplePayloads())
    first = (1, 2, 3, 4, 5)
    second = (1, 2, 3, 9, 9, 9)
    tree.insert(first, tokens_of(first))
    tree.insert(second, tokens_of(second))

    found = tree.match((1, 2, 3, 9, 9, 7))

    assert found.length == 5
    assert [start for start, _ in found.segments] == [0, 3]
    assert sum((payload for _, payload in found.segments), ()) == (1, 2, 3, 9, 9)
    assert tree.cached_tokens == 8
    for node in tree.nodes():
        assert node.payload == node.tokens
    tree.check()


def test_an_insert_adds_only_the_tokens_that_the_tree_lacks():
    tree = RadixTree(64, LengthPayloads())
    asked = []

    def source(start, stop):
        asked.append((start, stop))
        return stop - start

    assert tree.insert((5, 6, 7), source) == 3
    assert tree.insert((5, 6, 7), source) == 0
    assert tree.insert((5, 6), source) == 0
    assert tree.insert((5, 6, 8, 8), source) == 2
    assert asked == [(0, 3), (2, 4)]
    assert tree.cached_tokens == tree.inserted_tokens == 5
    tree.check()


def test_longest_prefix_reads_only():
    tree = RadixTree(64, TuplePayloads())
    tree.insert((1, 2, 3, 4), tokens_of((1, 2, 3, 4)))
    edges = len(tree.nodes())
    clock = tree._clock

    assert tree.longest_prefix((1, 2, 7)) == 2
    assert tree.longest_prefix((9,)) == 0
    assert tree.longest_prefix((1, 2, 3, 4, 5)) == 4
    assert len(tree.nodes()) == edges and tree._clock == clock


def test_a_match_inside_an_edge_splits_it_so_one_edge_has_one_stamp():
    tree = RadixTree(64, TuplePayloads())
    tree.insert((1, 2, 3, 4), tokens_of((1, 2, 3, 4)))

    assert tree.match((1, 2)).length == 2

    stamps = {node.tokens: node.stamp for node in tree.nodes()}
    assert sorted(stamps) == [(1, 2), (3, 4)]
    assert stamps[(1, 2)] > stamps[(3, 4)]
    tree.check()


def test_the_oldest_leaf_loses_exactly_the_excess_tokens():
    tree = RadixTree(6, TuplePayloads())
    tree.insert((1, 1, 1, 1), tokens_of((1, 1, 1, 1)))
    tree.insert((2, 2), tokens_of((2, 2)))

    tree.insert((3, 3, 3), tokens_of((3, 3, 3)))

    assert tree.cached_tokens == 6
    assert tree.evicted_tokens == 3
    assert cached_prefixes(tree) == {(1,), (2,), (2, 2), (3,), (3, 3), (3, 3, 3)}
    for node in tree.nodes():
        assert node.payload == node.tokens
    tree.check()


def test_a_recent_match_keeps_its_path_and_an_old_leaf_goes_whole():
    tree = RadixTree(6, TuplePayloads())
    tree.insert((1, 1, 1), tokens_of((1, 1, 1)))
    tree.insert((2, 2, 2), tokens_of((2, 2, 2)))
    tree.match((1, 1, 1))

    tree.insert((3, 3, 3), tokens_of((3, 3, 3)))

    assert cached_prefixes(tree) == {(1,), (1, 1), (1, 1, 1), (3,), (3, 3), (3, 3, 3)}
    assert tree.evicted_tokens == 3


def test_a_cut_leaf_leaves_its_parent_as_the_next_leaf():
    tree = RadixTree(5, TuplePayloads())
    tree.insert((1, 2, 3), tokens_of((1, 2, 3)))
    tree.insert((1, 2, 4), tokens_of((1, 2, 4)))
    tree.match((1, 2, 4))

    tree.insert((7, 7, 7), tokens_of((7, 7, 7)))

    assert cached_prefixes(tree) == {(1,), (1, 2), (7,), (7, 7), (7, 7, 7)}
    tree.check()


@pytest.mark.parametrize("seed", range(12))
def test_the_tree_holds_what_a_model_of_single_tokens_holds(seed):
    draw = random.Random(seed)
    capacity = draw.randint(4, 14)
    tree = RadixTree(capacity, TuplePayloads())
    model = TokenModel(capacity)
    for _ in range(80):
        tokens = tuple(draw.randint(0, 2) for _ in range(draw.randint(1, 7)))
        action = draw.random()
        if action < 0.2:
            assert tree.longest_prefix(tokens) == model.longest(tokens)
        elif action < 0.5:
            found = tree.match(tokens)
            assert found.length == model.match(tokens)
            joined = sum((payload for _, payload in found.segments), ())
            assert joined == tokens[: found.length]
        elif len(tokens) <= capacity:
            assert tree.insert(tokens, tokens_of(tokens)) == model.insert(tokens)
        assert cached_prefixes(tree) == set(model.stamps)
        assert tree.cached_tokens == len(model.stamps)
        assert tree.evicted_tokens == model.evicted
        for node in tree.nodes():
            assert node.payload == node.tokens
        tree.check()


def test_the_tree_refuses_a_bad_capacity_and_an_empty_insert():
    with pytest.raises(RadixServeError, match="capacity_tokens"):
        RadixTree(0, LengthPayloads())
    with pytest.raises(RadixServeError, match="capacity_tokens"):
        RadixTree(True, LengthPayloads())
    with pytest.raises(RadixServeError, match="at least one token"):
        RadixTree(4, LengthPayloads()).insert((), lambda start, stop: 0)


def test_the_storage_bytes_follow_the_payloads():
    tree = RadixTree(8, TuplePayloads())
    tree.insert((1, 2, 3), tokens_of((1, 2, 3)))
    tree.insert((1, 2, 5, 6), tokens_of((1, 2, 5, 6)))

    assert tree.storage_bytes() == tree.cached_tokens == 5
    assert RadixTree(8, LengthPayloads()).storage_bytes() == 0


def test_clear_drops_every_edge_and_its_payload():
    tree = RadixTree(16, TuplePayloads())
    tree.insert((1, 2, 3), tokens_of((1, 2, 3)))
    tree.insert((1, 2, 7, 7), tokens_of((1, 2, 7, 7)))
    edges = tree.nodes()
    assert len(edges) == 3

    tree.clear()

    assert tree.nodes() == [] and tree.cached_tokens == 0
    for node in edges:
        assert node.parent is None and node.payload is None
        assert node.children == {} and not node.live
    tree.check()
    assert tree.match((1, 2, 3)).length == 0
