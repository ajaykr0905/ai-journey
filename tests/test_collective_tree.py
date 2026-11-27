"""Tests of NCCL's binary tree shape and the level-by-level tree all-reduce."""

import pytest

from ai_journey.collective_schedule import CollectiveError, check_allreduce
from ai_journey.collective_tree import (
    PHASES,
    RankTree,
    ceil_log2,
    nccl_btree,
    tree_schedule,
)

RANKS = range(2, 17)


def sizes(ranks):
    return sorted({1, 2, 3, ranks - 1, ranks, ranks + 1, 2 * ranks + 3, 97, 1000})


def test_the_fourteen_rank_tree_is_the_trees_cc_illustration():
    # From the comment above ncclGetBtree in NCCL src/graph/trees.cc.
    tree = nccl_btree(14)
    drawn = {
        0: (8,),
        8: (4, 12),
        4: (2, 6),
        12: (10, 13),
        2: (1, 3),
        6: (5, 7),
        10: (9, 11),
    }

    assert {rank: tree.children[rank] for rank in drawn} == drawn
    assert all(tree.children[rank] == () for rank in range(1, 14, 2))
    assert tree.root == 0 and tree.parents[13] == 12 and tree.parents[9] == 10


@pytest.mark.parametrize("ranks", RANKS)
def test_the_tree_shape_follows_the_bit_rules(ranks):
    tree = nccl_btree(ranks)
    depth = ceil_log2(ranks)

    assert tree.depth == depth
    assert tree.children[0] == (1 << (depth - 1),)
    assert tree.interior == frozenset(range(0, ranks, 2))
    assert tree.leaves == frozenset(range(1, ranks, 2))
    for rank in range(1, ranks):
        bit = rank & -rank
        parent = (rank ^ bit) | (bit << 1)
        assert tree.parents[rank] == (parent if parent < ranks else rank ^ bit)
    one_child_below_root = ranks >= 3 and (ranks - 1) & (ranks - 2) == 0
    expected = [1] + [2] * (depth - 1)
    if one_child_below_root:
        expected[1] = 1
    assert list(tree.level_fanout) == expected


@pytest.mark.parametrize("ranks", RANKS)
def test_every_rank_ends_with_the_numpy_sum(ranks):
    for elements in sizes(ranks):
        check = check_allreduce(tree_schedule(ranks, elements), seed=83)

        assert check.ranks_matching_sum == ranks, (ranks, elements)
        assert check.contributions_exact, (ranks, elements)


@pytest.mark.parametrize("ranks", RANKS)
def test_each_level_sends_up_and_then_down_in_one_step(ranks):
    elements = 2 * ranks + 3
    schedule = tree_schedule(ranks, elements)
    tree = nccl_btree(ranks)
    depth = tree.depth
    loads = schedule.step_loads()

    assert len(schedule.steps) == 2 * depth
    assert [step.phase for step in schedule.steps] == [PHASES[0]] * depth + [
        PHASES[1]
    ] * depth
    for index in range(depth):
        up = schedule.steps[index]
        level = depth - index
        assert {t.source for t in up.transfers} == {
            rank for rank in range(ranks) if tree.depths[rank] == level
        }
        assert all(t.destination == tree.parents[t.source] for t in up.transfers)
        down = schedule.steps[depth + index]
        assert sorted((t.source, t.destination) for t in down.transfers) == sorted(
            (tree.parents[rank], rank)
            for rank in range(ranks)
            if tree.depths[rank] == index + 1
        )
        # A parent with two children receives, or sends, two whole buffers.
        fanout = tree.level_fanout[level - 1]
        assert loads[index].critical == fanout * elements * 4
        assert loads[depth + index].critical == tree.level_fanout[index] * elements * 4


def test_a_rank_tree_refuses_a_broken_shape():
    with pytest.raises(CollectiveError, match="one root"):
        RankTree((-1, -1), ((), ()))
    with pytest.raises(CollectiveError, match="cycle"):
        RankTree((-1, 2, 1), ((), (2,), (1,)))
    with pytest.raises(CollectiveError, match="child of its parent"):
        RankTree((-1, 0), ((), ()))
    with pytest.raises(CollectiveError, match="name its parent"):
        RankTree((-1, 0, 0), ((1, 2), (2,), ()))
    with pytest.raises(CollectiveError, match="at most two"):
        RankTree((-1, 0, 0, 0), ((1, 2, 3), (), (), ()))
    with pytest.raises(CollectiveError, match="child twice"):
        RankTree((-1, 0), ((1, 1), ()))
    with pytest.raises(CollectiveError, match="permutation"):
        nccl_btree(4).relabel((0, 0, 1, 2))
    with pytest.raises(CollectiveError, match="ranks"):
        nccl_btree(1)
