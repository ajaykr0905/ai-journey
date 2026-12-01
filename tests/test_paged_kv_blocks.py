"""Unit and property tests of the exact paged KV block manager."""

import itertools
import random
from collections import Counter, defaultdict

import pytest

from ai_journey.paged_kv_blocks import (
    MAX_GROUP_SEQUENCES,
    BlockManager,
    OutOfBlocksError,
    PagedKVError,
    PoolConfig,
    blocks_for,
)


def manager(block_size=4, gpu_blocks=8, order=None):
    return BlockManager(PoolConfig(block_size, gpu_blocks, order))


def test_blocks_for_rounds_up_to_whole_blocks():
    assert [blocks_for(tokens, 4) for tokens in (1, 4, 5, 8, 9)] == [1, 1, 2, 2, 3]
    assert blocks_for(2048, 16) == 128


def test_admit_stores_the_prompt_left_to_right_and_counts_each_sequence():
    pool = manager()
    blocks = pool.admit("g", tuple(range(10)), ("a", "b", "c"))

    assert blocks == (0, 1, 2)
    assert [pool.block_slots(block) for block in blocks] == [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (8, 9),
    ]
    assert [pool.refcount(block) for block in blocks] == [3, 3, 3]
    assert pool.tokens("b") == tuple(range(10))
    assert pool.free_list() == (3, 4, 5, 6, 7)
    assert pool.used_gpu_blocks == 3 and pool.free_gpu_blocks == 5
    pool.check()


def test_append_takes_a_block_only_when_the_last_block_is_full():
    pool = manager(block_size=2)
    pool.admit("g", (5, 6, 7), ("s",))

    first = pool.append("s", 8)
    second = pool.append("s", 9)

    assert (first.allocated, first.physical, first.position) == (None, 1, 3)
    assert (second.allocated, second.physical, second.position) == (2, 2, 4)
    assert pool.table("s").physical() == (0, 1, 2)
    assert pool.length("s") == 5
    pool.check()


def test_free_returns_a_shared_block_only_when_its_last_reference_goes():
    pool = manager(block_size=2)
    pool.admit("g", (1, 2, 3), ("parent",))
    pool.fork("parent", "child")
    assert [pool.refcount(block) for block in (0, 1)] == [2, 2]

    assert pool.free("parent") == ()
    assert [pool.refcount(block) for block in (0, 1)] == [1, 1]
    assert pool.free("child") == (0, 1)
    assert pool.free_list() == (2, 3, 4, 5, 6, 7, 0, 1)
    assert pool.groups() == ()
    pool.check()


def test_a_full_shared_last_block_is_never_copied():
    pool = manager(block_size=2)
    pool.admit("g", (1, 2), ("a", "b"))

    results = [pool.append("a", 3), pool.append("b", 4)]

    assert [(item.allocated, item.copied_from) for item in results] == [
        (1, None),
        (2, None),
    ]
    assert pool.refcount(0) == 2
    pool.check()


def test_operations_that_do_not_fit_change_nothing():
    pool = manager(block_size=2, gpu_blocks=3)
    pool.admit("g", (1, 2, 3), ("a", "b"))
    before = pool.state()

    with pytest.raises(OutOfBlocksError):
        pool.admit("h", (1, 2, 3), ("c",))
    assert pool.state() == before
    # The copy for "a" takes the last free block.
    assert pool.append("a", 4).copied_from == 1
    after_copy = pool.state()
    with pytest.raises(OutOfBlocksError):
        pool.append("a", 5)
    assert pool.state() == after_copy
    # "b" now holds block 1 alone, so it writes in place with no free block.
    assert pool.append("b", 5).allocated is None
    assert pool.free_gpu_blocks == 0
    pool.check()


def test_append_need_counts_new_blocks_and_copies():
    pool = manager(block_size=4, gpu_blocks=16)
    pool.admit("p", (1, 2, 3, 4, 5), ("a", "b", "c"))
    pool.admit("q", (1, 2, 3, 4), ("d", "e"))

    # Three sharers of a partial block need two copies; full blocks need one each.
    assert pool.append_need("p") == 2
    assert pool.append_need("q") == 2
    taken = pool.used_gpu_blocks
    for name in ("a", "b", "c"):
        pool.append(name, 9)
    assert pool.used_gpu_blocks - taken == 2


@pytest.mark.parametrize(
    "arguments",
    [
        (0, 4, None),
        (257, 4, None),
        (True, 4, None),
        (4, 0, None),
        (4, 3, (0, 1)),
        (4, 3, (0, 1, 1)),
        (4, 3, [0, 1, 2]),
        (4, 2, (0, True)),
    ],
)
def test_pool_config_refuses_bad_values(arguments):
    with pytest.raises(PagedKVError):
        PoolConfig(*arguments)


def test_operations_refuse_bad_names_tokens_and_targets():
    pool = manager()
    pool.admit("g", (1,), ("a",))
    with pytest.raises(PagedKVError, match="already exists"):
        pool.admit("g", (1,), ("z",))
    with pytest.raises(PagedKVError, match="already exists"):
        pool.admit("h", (1,), ("a",))
    with pytest.raises(PagedKVError, match="repeat"):
        pool.admit("h", (1,), ("x", "x"))
    for prompt in ((), [1], (True,), (-1,), (1 << 31,)):
        with pytest.raises(PagedKVError):
            pool.admit("h", prompt, ("x",))
    with pytest.raises(PagedKVError):
        pool.admit("bad group", (1,), ("x",))
    with pytest.raises(PagedKVError):
        pool.admit("h", (1,), ())
    with pytest.raises(PagedKVError, match="unknown sequence"):
        pool.append("nobody", 1)
    with pytest.raises(PagedKVError):
        pool.append("a", False)
    with pytest.raises(PagedKVError, match="unknown sequence"):
        pool.fork("nobody", "x")
    with pytest.raises(PagedKVError, match="already exists"):
        pool.fork("a", "a")
    with pytest.raises(PagedKVError, match="unknown sequence"):
        pool.free("nobody")
    with pytest.raises(PagedKVError, match="unknown group"):
        pool.append_need("nobody")
    with pytest.raises(TypeError):
        BlockManager((4, 8))


def test_a_group_holds_at_most_the_declared_number_of_sequences():
    pool = manager(gpu_blocks=2)
    names = tuple(f"s{index}" for index in range(MAX_GROUP_SEQUENCES))
    pool.admit("g", (1,), names)
    with pytest.raises(PagedKVError, match="at most"):
        pool.fork("s0", "extra")


def corrupt(pool, change):
    change(pool)
    with pytest.raises(PagedKVError):
        pool.check()


@pytest.mark.parametrize(
    "change",
    [
        lambda pool: pool._gpu.refcount.__setitem__(0, 2),
        lambda pool: pool._gpu.refcount.__setitem__(5, -1),
        lambda pool: pool._gpu.free.append(5),
        lambda pool: pool._gpu.free.append(0),
        lambda pool: pool._gpu.free.append(99),
        lambda pool: pool._gpu.slots[5].append(1),
        lambda pool: pool._gpu.slots[0].pop(),
        lambda pool: pool._tables["a"].__setitem__(0, 5),
        lambda pool: pool._tables["a"].append(0),
        lambda pool: pool._lengths.__setitem__("a", 3),
        lambda pool: pool._group_of.__setitem__("a", "h"),
        lambda pool: pool._members.__setitem__("empty", []),
    ],
)
def test_check_catches_each_kind_of_corruption(change):
    pool = manager(block_size=4, gpu_blocks=8)
    pool.admit("g", (1, 2, 3, 4, 5), ("a",))
    pool.check()
    corrupt(pool, change)


def test_check_catches_a_block_shared_across_groups_or_indexes():
    pool = manager(block_size=2, gpu_blocks=8)
    pool.admit("g", (1, 2, 3), ("a",))
    pool.admit("h", (1, 2, 3), ("b",))

    def share_across_groups(state):
        state._gpu.release(state._tables["b"][0])
        state._tables["b"][0] = state._tables["a"][0]
        state._gpu.refcount[state._tables["a"][0]] += 1

    corrupt(pool, share_across_groups)


def recount(pool):
    """Recount every reference from the public tables alone."""

    references = Counter()
    places = defaultdict(set)
    for group in pool.groups():
        for name in pool.sequences(group):
            for entry in pool.table(name).entries:
                references[entry.physical] += 1
                places[entry.physical].add((group, entry.logical))
    return references, places


def random_run(seed, steps):
    """Drive admit, append, fork, free and group steps against a shadow copy."""

    rng = random.Random(seed)
    block_size = rng.choice((1, 2, 3, 4, 8, 16))
    gpu_blocks = rng.randint(3, 40)
    order = list(range(gpu_blocks))
    rng.shuffle(order)
    pool = BlockManager(PoolConfig(block_size, gpu_blocks, tuple(order)))
    shadow = {}
    names = itertools.count()
    tokens = itertools.count()
    kinds = ("admit", "append", "fork", "free", "group")
    events = Counter()
    for _ in range(steps):
        counts = [pool.refcount(block) for block in range(gpu_blocks)]
        state = pool.state()
        kind = rng.choices(kinds, weights=(3, 12, 3, 4, 3))[0] if shadow else "admit"
        freed = ()
        try:
            if kind == "admit":
                group = f"g{next(names)}"
                width = rng.randint(1, 4)
                members = tuple(f"{group}.{index}" for index in range(width))
                length = rng.randint(1, 3 * block_size + 1)
                prompt = tuple(next(tokens) for _ in range(length))
                pool.admit(group, prompt, members)
                shadow.update({name: list(prompt) for name in members})
            elif kind == "append":
                name = rng.choice(sorted(shadow))
                token = next(tokens)
                pool.append(name, token)
                shadow[name].append(token)
            elif kind == "fork":
                parent = rng.choice(sorted(shadow))
                child = f"f{next(names)}"
                pool.fork(parent, child)
                shadow[child] = list(shadow[parent])
            elif kind == "free":
                name = rng.choice(sorted(shadow))
                freed = pool.free(name)
                del shadow[name]
            else:
                group = rng.choice(pool.groups())
                need = pool.append_need(group)
                used = pool.used_gpu_blocks
                if need > pool.free_gpu_blocks:
                    kind = "skipped"
                else:
                    for name in pool.sequences(group):
                        token = next(tokens)
                        pool.append(name, token)
                        shadow[name].append(token)
                    assert pool.used_gpu_blocks - used == need
        except OutOfBlocksError:
            # A refused operation changes nothing at all.
            assert pool.state() == state
            events["refused"] += 1
            continue
        except PagedKVError as error:
            if "at most" not in str(error):
                raise
            assert pool.state() == state
            continue
        events[kind] += 1
        pool.check()
        for name, values in shadow.items():
            assert pool.tokens(name) == tuple(values)
        # Counts reach 0 only in a free call, and only for the blocks it returns.
        for block in range(gpu_blocks):
            if counts[block] and not pool.refcount(block):
                assert kind == "free" and block in freed
                assert block in pool.free_list()
        # No block is in two places unless it is shared and its count says so.
        references, places = recount(pool)
        for block in range(gpu_blocks):
            assert references[block] == pool.refcount(block)
            if references[block] > 1:
                assert len(places[block]) == 1
        assert pool.used_gpu_blocks + pool.free_gpu_blocks == gpu_blocks
        assert len(set(pool.free_list())) == pool.free_gpu_blocks
    return events


@pytest.mark.parametrize("seed", range(40))
def test_random_admit_append_fork_and_free_keep_every_invariant(seed):
    events = random_run(seed, 300)

    assert events["admit"] and events["append"]
