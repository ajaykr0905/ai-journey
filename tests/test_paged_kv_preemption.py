"""Tests of all-or-nothing preemption by swap and by recompute in the block manager."""

import itertools
import random
from collections import Counter

import pytest

from ai_journey.paged_kv_blocks import (
    CPU,
    GPU,
    WAITING,
    BlockManager,
    OutOfBlocksError,
    PagedKVError,
    PoolConfig,
    SwapSpaceError,
)
from ai_journey.paged_kv_examples import (
    PREEMPT_RECOMPUTE,
    PREEMPT_SWAP,
    run_example,
    words_of,
)


def physical(step, sequence):
    for table in step["tables"]:
        if table["sequence"] == sequence:
            return table["location"], [entry["physical"] for entry in table["entries"]]
    raise AssertionError(sequence)


def two_samples(cpu_blocks=6):
    """A request of one sequence and a later one of two samples, as in the example."""

    pool = BlockManager(PoolConfig(block_size=2, gpu_blocks=6, cpu_blocks=cpu_blocks))
    pool.admit("A", (1, 2, 3), ("A",))
    pool.admit("B", (4, 5, 6), ("B1", "B2"))
    pool.append("B1", 7)
    pool.append("B2", 8)
    return pool


def test_a_swap_moves_the_whole_group_and_keeps_its_sharing():
    manager, steps = run_example(PREEMPT_SWAP)
    swap_out = steps[7]

    # B's three distinct blocks go to CPU blocks 0 to 2 in order of first use.
    assert swap_out["result"] == [[2, 0], [4, 1], [3, 2]]
    assert physical(swap_out, "B1") == (CPU, [0, 1])
    assert physical(swap_out, "B2") == (CPU, [0, 2])
    assert swap_out["free_list"] == [2, 4, 3]
    # A takes the first freed GPU block for its next token.
    assert steps[8]["result"]["allocated"] == 2
    swap_in = steps[10]
    assert swap_in["result"] == [[0, 4], [1, 3], [2, 0]]
    assert physical(swap_in, "B1") == (GPU, [4, 3])
    assert physical(swap_in, "B2") == (GPU, [4, 0])
    assert manager.refcount(4) == 2
    vocabulary = PREEMPT_SWAP.vocabulary()
    assert words_of(manager, "B1", vocabulary) == ["b1", "b2", "b3", "x1", "x2"]
    assert words_of(manager, "B2", vocabulary) == ["b1", "b2", "b3", "y1", "y2"]


def test_a_shared_block_is_one_cpu_block_with_the_same_count():
    pool = two_samples()
    pool.swap_out("B")

    assert pool.location("B") == CPU
    assert pool.refcount(0, CPU) == 2
    assert pool.block_slots(0, CPU) == (4, 5)
    assert pool.sharing("B") == (3, 4)
    assert pool.used_cpu_blocks == 3 and pool.free_cpu_blocks == 3
    assert all(entry.physical < 3 for entry in pool.table("B1").entries)
    pool.check()


def test_a_recompute_keeps_only_token_ids_and_stores_them_again():
    manager, steps = run_example(PREEMPT_RECOMPUTE)
    evict = steps[7]

    assert evict["result"] == [2, 3, 4]
    assert physical(evict, "B") == (WAITING, [])
    assert evict["free_list"] == [2, 3, 4]
    restore = steps[10]
    assert restore["result"] == [3, 4, 0]
    assert physical(restore, "B") == (GPU, [3, 4, 0])
    assert words_of(manager, "B", PREEMPT_RECOMPUTE.vocabulary()) == [
        "b1",
        "b2",
        "b3",
        "b4",
        "b5",
        "b6",
    ]


def test_waiting_groups_keep_their_tokens_and_hold_no_block():
    pool = two_samples()
    pool.free("B2")
    pool.evict("B")

    assert pool.tokens("B1") == (4, 5, 6, 7)
    assert pool.table("B1").entries == ()
    assert pool.restore_need("B") == 2
    assert pool.sharing() == (2, 2)
    assert pool.free("B1") == ()
    assert "B" not in pool.groups()
    pool.check()


def test_refused_preemptions_change_nothing():
    pool = two_samples(cpu_blocks=2)
    state = pool.state()
    with pytest.raises(SwapSpaceError):
        pool.swap_out("B")
    with pytest.raises(PagedKVError, match="group of one sequence"):
        pool.evict("B")
    assert pool.state() == state

    roomy = two_samples()
    roomy.swap_out("B")
    for token in (9, 10, 11):
        roomy.append("A", token)
    roomy.admit("C", (1, 2, 3, 4), ("C",))
    # B needs its 3 distinct blocks back and the GPU free list holds 1.
    assert (roomy.restore_need("B"), roomy.free_gpu_blocks) == (3, 1)
    state = roomy.state()
    with pytest.raises(OutOfBlocksError):
        roomy.swap_in("B")
    assert roomy.state() == state
    roomy.free("C")
    # B2 drops its private CPU block; B1 keeps the shared one and its own.
    assert roomy.free("B2") == (2,)
    assert (roomy.restore_need("B"), roomy.free_gpu_blocks) == (2, 3)
    roomy.swap_in("B")
    roomy.evict("B")
    roomy.admit("D", (1, 2, 3), ("D",))
    assert (roomy.restore_need("B"), roomy.free_gpu_blocks) == (2, 1)
    state = roomy.state()
    with pytest.raises(OutOfBlocksError):
        roomy.restore("B")
    assert roomy.state() == state
    roomy.check()


def test_each_operation_needs_its_group_in_the_right_place():
    pool = two_samples()
    pool.swap_out("B")
    for call in (
        lambda: pool.append("B1", 1),
        lambda: pool.fork("B1", "B3"),
        lambda: pool.append_need("B"),
        lambda: pool.swap_out("B"),
        lambda: pool.evict("B"),
        lambda: pool.restore("B"),
        lambda: pool.swap_in("A"),
        lambda: pool.restore("A"),
        lambda: pool.restore_need("A"),
    ):
        with pytest.raises(PagedKVError):
            call()
    assert pool.free("B1") == (1,)
    assert pool.free("B2") == (0, 2)
    assert pool.free_list(CPU) == (3, 4, 5, 1, 0, 2)
    with pytest.raises(PagedKVError, match="device"):
        pool.free_list("disk")
    pool.check()


@pytest.mark.parametrize(
    "change",
    [
        lambda pool: pool._kept.__setitem__("B1", (1,)),
        lambda pool: pool._where.__setitem__("A", "disk"),
        lambda pool: pool._cpu.refcount.__setitem__(0, 3),
        lambda pool: pool._tables.__setitem__("B1", [0, 1]),
        lambda pool: pool._kept.__setitem__("A", (1, 2, 3)),
    ],
)
def test_check_catches_corrupt_preemption_records(change):
    pool = two_samples()
    pool.free("B2")
    pool.swap_out("B")
    pool.swap_in("B")
    pool.evict("B")
    pool.check()
    change(pool)
    with pytest.raises(PagedKVError):
        pool.check()


def counts(pool, device, size):
    return [pool.refcount(block, device) for block in range(size)]


def random_preemption_run(seed, steps):
    """Mix every operation, preemptions included, against a shadow copy."""

    rng = random.Random(seed)
    block_size = rng.choice((1, 2, 4, 8))
    gpu_blocks = rng.randint(4, 32)
    cpu_blocks = rng.randint(0, 40)
    pool = BlockManager(PoolConfig(block_size, gpu_blocks, cpu_blocks=cpu_blocks))
    shadow = {}
    names = itertools.count()
    tokens = itertools.count()
    events = Counter()
    kinds = (
        "admit",
        "append",
        "fork",
        "free",
        "swap_out",
        "swap_in",
        "evict",
        "restore",
    )
    for _ in range(steps):
        before = {
            GPU: counts(pool, GPU, gpu_blocks),
            CPU: counts(pool, CPU, cpu_blocks),
        }
        state = pool.state()
        kind = rng.choice(kinds) if shadow else "admit"
        groups = pool.groups()
        released = {GPU: set(), CPU: set()}
        try:
            if kind == "admit":
                group = f"g{next(names)}"
                members = tuple(
                    f"{group}.{index}" for index in range(rng.randint(1, 3))
                )
                prompt = tuple(
                    next(tokens) for _ in range(rng.randint(1, 2 * block_size + 1))
                )
                pool.admit(group, prompt, members)
                shadow.update({name: list(prompt) for name in members})
            elif kind in ("append", "fork"):
                running = [
                    name
                    for group in groups
                    if pool.location(group) == GPU
                    for name in pool.sequences(group)
                ]
                if not running:
                    continue
                name = rng.choice(running)
                if kind == "append":
                    token = next(tokens)
                    pool.append(name, token)
                    shadow[name].append(token)
                else:
                    child = f"f{next(names)}"
                    pool.fork(name, child)
                    shadow[child] = list(shadow[name])
            elif kind == "free":
                name = rng.choice(sorted(shadow))
                device = pool.location(pool.group_of(name))
                freed = pool.free(name)
                if device != WAITING:
                    released[device].update(freed)
                del shadow[name]
            else:
                group = rng.choice(groups)
                result = getattr(pool, kind)(group)
                if kind == "swap_out":
                    released[GPU].update(source for source, _ in result)
                elif kind == "swap_in":
                    released[CPU].update(source for source, _ in result)
                elif kind == "evict":
                    released[GPU].update(result)
                assert (
                    pool.location(group)
                    == {
                        "swap_out": CPU,
                        "swap_in": GPU,
                        "evict": WAITING,
                        "restore": GPU,
                    }[kind]
                )
                # All or nothing: every sequence of the group moved together.
                locations = {
                    pool.table(name).location for name in pool.sequences(group)
                }
                assert locations == {pool.location(group)}
        except (OutOfBlocksError, SwapSpaceError):
            assert pool.state() == state
            events["refused"] += 1
            continue
        except PagedKVError as error:
            message = str(error)
            if not any(
                text in message for text in ("is not on", "group of one", "at most")
            ):
                raise
            assert pool.state() == state
            continue
        events[kind] += 1
        pool.check()
        for name, values in shadow.items():
            assert pool.tokens(name) == tuple(values)
        # A count reaches 0 only when the same call returns the block to its list.
        for device, size in ((GPU, gpu_blocks), (CPU, cpu_blocks)):
            after = counts(pool, device, size)
            for block in range(size):
                if before[device][block] and not after[block]:
                    assert block in released[device]
                    assert block in pool.free_list(device)
    return events


@pytest.mark.parametrize("seed", range(30))
def test_random_runs_with_swaps_and_recomputes_keep_every_invariant(seed):
    events = random_preemption_run(seed, 400)

    assert events["admit"] and events["append"]


def test_the_random_runs_reach_every_preemption():
    total = Counter()
    for seed in range(30):
        total += random_preemption_run(seed, 400)

    for kind in ("swap_out", "swap_in", "evict", "restore", "refused"):
        assert total[kind] > 20, kind
