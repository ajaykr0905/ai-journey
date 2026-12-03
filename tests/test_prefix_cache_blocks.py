"""Tests of the chained block keys and the block pool of the Day 87 prefix cache."""

import json
import random
from hashlib import sha256

import pytest

from ai_journey.prefix_cache_blocks import (
    BlockPool,
    BlockState,
    PrefixCacheError,
    block_key,
    prefix_keys,
)


def expected_key(parent, tokens):
    # The encoding is pinned here independently of the module.
    text = "[" + json.dumps(parent) + ",[" + ",".join(map(str, tokens)) + "]]"
    return sha256(text.encode("ascii")).hexdigest()


def fill(pool, block_id, tokens, parent=None):
    for token in tokens:
        pool.write(block_id, token, bytes([token % 256 or 1]))
    if len(pool.state(block_id).tokens) == pool.block_size:
        return pool.cache(block_id, parent)
    return None


def test_a_block_key_is_sha256_of_its_parent_key_and_tokens():
    first = block_key(None, (1, 2, 3, 4))

    assert first == expected_key(None, (1, 2, 3, 4))
    assert block_key(first, (5, 6)) == expected_key(first, (5, 6))
    assert len(first) == 64


def test_the_chain_makes_a_key_name_the_whole_prefix():
    a = prefix_keys((1, 2, 3, 4, 5, 6, 7, 8, 9), 4)
    b = prefix_keys((1, 2, 3, 4, 5, 6, 7, 8), 4)
    c = prefix_keys((0, 2, 3, 4, 5, 6, 7, 8), 4)

    # The partial block of 9 tokens gets no key.
    assert len(a) == 2 and a == b
    # Equal tokens 5 to 8 under a different first block give a different key.
    assert c[0] != a[0] and c[1] != a[1]
    assert block_key(a[0], (5, 6, 7, 8)) == a[1]
    assert prefix_keys((1, 2, 3), 4) == ()


@pytest.mark.parametrize(
    ("parent", "tokens"),
    (
        ("abc", (1,)),
        (None, ()),
        (None, [1, 2]),
        (None, (True,)),
        (None, (-1,)),
        (None, (1 << 31,)),
    ),
)
def test_block_key_refuses_bad_inputs(parent, tokens):
    with pytest.raises(PrefixCacheError):
        block_key(parent, tokens)


def test_allocation_pops_the_head_and_release_appends_in_the_given_order():
    pool = BlockPool(6, 2)

    assert pool.free_queue() == (0, 1, 2, 3, 4, 5)
    assert pool.allocate(3) == ((0, 1, 2), ())
    assert pool.free_queue() == (3, 4, 5)
    assert pool.release((2, 1, 0)) == (2, 1, 0)
    assert pool.free_queue() == (3, 4, 5, 2, 1, 0)
    assert pool.used_count() == 0 and pool.peak_used == 3
    pool.check()


def test_a_cached_free_block_is_a_hit_until_an_allocation_evicts_it():
    pool = BlockPool(3, 2)
    (first, second, _), _ = pool.allocate(3)
    key = fill(pool, first, (7, 8))
    fill(pool, second, (9,))
    pool.release((second, first))

    # Block 0 keeps its key at count zero: a cached free block.
    assert pool.lookup(key) == first
    assert pool.state(first) == BlockState(first, 0, key, (7, 8))
    assert pool.free_queue() == (second, first)
    # A hit takes it out of the free queue, so nothing can evict it.
    pool.touch((first,))
    assert pool.free_queue() == (second,) and pool.ref_count(first) == 1
    pool.release((first,))
    assert pool.allocate(1) == ((second,), ())
    assert pool.allocate(1) == ((first,), (first,))
    assert pool.lookup(key) is None and pool.evictions == 1
    pool.check()


def test_a_second_block_with_one_key_is_a_duplicate_and_lookup_takes_the_first():
    pool = BlockPool(2, 2)
    (first, second), _ = pool.allocate(2)
    key = fill(pool, first, (3, 4))

    assert fill(pool, second, (3, 4)) == key
    assert pool.duplicates == 1
    assert pool.cached_map() == {key: (first, second)}
    assert pool.lookup(key) == first
    pool.release((first, second))
    assert pool.allocate(1) == ((first,), (first,))
    assert pool.lookup(key) == second
    pool.check()


def test_writes_reach_only_a_partial_uncached_block_with_one_owner():
    pool = BlockPool(2, 2)
    (block, other), _ = pool.allocate(2)
    fill(pool, block, (1, 2))

    with pytest.raises(PrefixCacheError, match="sole owner"):
        pool.write(block, 3, b"\x01")
    pool.write(other, 5, b"\x01")
    with pytest.raises(PrefixCacheError, match="only a full block"):
        pool.cache(other, None)
    pool.write(other, 6, b"\x01")
    with pytest.raises(PrefixCacheError, match="full"):
        pool.write(other, 7, b"\x01")
    pool.release((other,))
    with pytest.raises(PrefixCacheError, match="sole owner"):
        pool.write(other, 7, b"\x01")
    with pytest.raises(PrefixCacheError, match="is free"):
        pool.release((other,))
    with pytest.raises(PrefixCacheError, match="only a cached block"):
        pool.touch((other,))


def test_refused_steps_leave_the_pool_unchanged():
    pool = BlockPool(2, 2)
    before = pool.free_queue()

    with pytest.raises(PrefixCacheError, match="cannot allocate 3"):
        pool.allocate(3)
    with pytest.raises(PrefixCacheError):
        pool.allocate(True)
    with pytest.raises(PrefixCacheError):
        pool.state(2)
    assert pool.free_queue() == before and pool.used_count() == 0
    with pytest.raises(PrefixCacheError):
        BlockPool(0, 4)
    with pytest.raises(PrefixCacheError):
        BlockPool(4, 0)


def test_eviction_drops_the_lru_keys_of_free_blocks_only():
    pool = BlockPool(4, 1)
    blocks, _ = pool.allocate(4)
    keys = [fill(pool, block, (block + 10,)) for block in blocks]
    pool.release((2, 0, 3))

    assert pool.free_queue() == (2, 0, 3)
    assert pool.evict(2) == (2, 0)
    assert pool.lookup(keys[2]) is None and pool.lookup(keys[0]) is None
    # Block 1 is in use: no eviction reaches it, and block 3 stays cached.
    assert pool.evict(5) == (3,)
    assert pool.lookup(keys[1]) == 1 and pool.key(1) == keys[1]
    assert pool.free_queue() == (2, 0, 3)
    assert pool.evict(1) == ()
    pool.check()


def test_check_names_a_broken_invariant():
    pool = BlockPool(2, 1)
    (block,), _ = pool.allocate(1)
    fill(pool, block, (4,))
    pool._blocks[block].tokens[0] = 5

    with pytest.raises(PrefixCacheError, match="its key is not its parent"):
        pool.check()
    pool._blocks[block].tokens[0] = 4
    pool._blocks[1].ref_count = 1
    with pytest.raises(PrefixCacheError, match="disagrees with the free queue"):
        pool.check()


@pytest.mark.parametrize("seed", range(40))
def test_random_pool_steps_keep_every_invariant_and_never_evict_a_block_in_use(seed):
    rng = random.Random(seed)
    size = rng.choice((1, 2, 3))
    pool = BlockPool(rng.randint(3, 12), size)
    owners: list[list[int]] = []
    for _ in range(120):
        in_use = {block for owner in owners for block in owner}
        operation = rng.choice(("allocate", "touch", "release", "evict", "fill"))
        evicted = ()
        if operation == "allocate" and pool.free_count():
            blocks, evicted = pool.allocate(rng.randint(1, pool.free_count()))
            owners.append(list(blocks))
        elif operation == "touch":
            cached = sorted(
                {block for holders in pool.cached_map().values() for block in holders}
            )
            if cached:
                chosen = rng.sample(cached, rng.randint(1, len(cached)))
                pool.touch(chosen)
                owners.append(chosen)
        elif operation == "release" and owners:
            owner = owners.pop(rng.randrange(len(owners)))
            pool.release(reversed(owner))
        elif operation == "evict":
            evicted = pool.evict(rng.randint(0, 4))
        elif operation == "fill" and owners:
            for block in rng.choice(owners):
                state = pool.state(block)
                if state.key is None and state.ref_count == 1:
                    tokens = tuple(rng.randrange(3) for _ in range(size))
                    fill(pool, block, tokens[len(state.tokens) :])
        assert not set(evicted) & in_use
        pool.check()
        for block in range(pool.num_blocks):
            holders = sum(owner.count(block) for owner in owners)
            assert pool.ref_count(block) == holders
