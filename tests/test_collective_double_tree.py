"""Tests of NCCL's double binary tree and its level-by-level all-reduce."""

import pytest

from ai_journey.collective_double_tree import (
    double_tree_schedule,
    nccl_double_tree,
    tree_roles,
)
from ai_journey.collective_schedule import check_allreduce
from ai_journey.collective_tree import ceil_log2

RANKS = range(2, 17)


def sizes(ranks):
    return sorted({1, 2, 3, ranks - 1, ranks, ranks + 1, 2 * ranks + 3, 97, 1000})


def children(tree, ranks):
    return {rank: tree.children[rank] for rank in ranks if tree.children[rank]}


def test_the_mirror_and_shift_trees_are_the_trees_cc_illustrations():
    # From the comment above ncclGetDtree in NCCL src/graph/trees.cc.
    _, mirror = nccl_double_tree(12)
    _, shift = nccl_double_tree(13)

    assert mirror.root == 11
    assert children(mirror, range(12)) == {
        11: (3,),
        3: (7, 1),
        7: (9, 5),
        1: (2, 0),
        9: (10, 8),
        5: (6, 4),
    }
    assert shift.root == 1
    assert children(shift, range(13)) == {
        1: (9,),
        9: (5, 0),
        5: (3, 7),
        0: (11,),
        3: (2, 4),
        7: (6, 8),
        11: (10, 12),
    }


@pytest.mark.parametrize("ranks", RANKS)
def test_the_blog_statement_holds_for_even_n_only(ranks):
    first, second = nccl_double_tree(ranks)
    roles = tree_roles(ranks)

    assert first.depth == second.depth == ceil_log2(ranks)
    assert roles.leaves_in_both == ()
    if ranks % 2 == 0:
        assert roles.blog_statement_holds
        assert set(roles.first_nodes) | set(roles.second_nodes) == set(range(ranks))
    else:
        # Each tree has (n + 1) / 2 nodes, one more than n / 2 places allow.
        assert len(roles.first_nodes) == len(roles.second_nodes) == (ranks + 1) // 2
        assert roles.nodes_in_both == (0,)
        assert not roles.blog_statement_holds


@pytest.mark.parametrize("ranks", RANKS)
def test_every_rank_ends_with_the_numpy_sum(ranks):
    for elements in sizes(ranks):
        check = check_allreduce(double_tree_schedule(ranks, elements), seed=83)

        assert check.ranks_matching_sum == ranks, (ranks, elements)
        assert check.contributions_exact, (ranks, elements)


@pytest.mark.parametrize("ranks", RANKS)
def test_each_half_moves_only_on_its_own_tree(ranks):
    trees = nccl_double_tree(ranks)
    schedule = double_tree_schedule(ranks, 2 * ranks + 3)

    assert [chunk.size for chunk in schedule.chunks] == [ranks + 2, ranks + 1]
    assert len(schedule.steps) == 2 * trees[0].depth
    for step in schedule.steps:
        for transfer in step.transfers:
            tree = trees[transfer.chunk]
            assert transfer.source in (
                tree.parents[transfer.destination],
                *tree.children[transfer.destination],
            )
            if transfer.operation == "reduce":
                assert transfer.destination == tree.parents[transfer.source]


def test_one_element_leaves_the_second_tree_with_zero_byte_links():
    # S = 1 gives the second tree an empty chunk. Its transfers move 0 bytes,
    # and counts().links still counts their links.
    first, _ = nccl_double_tree(4)
    schedule = double_tree_schedule(4, 1)
    loads = schedule.step_loads()
    carrying = {(s, d) for load in loads for s, d, size in load.links if size}
    edges = {(rank, parent) for rank, parent in enumerate(first.parents) if parent >= 0}

    assert [chunk.size for chunk in schedule.chunks] == [1, 0]
    assert carrying == edges | {(parent, rank) for rank, parent in edges}
    assert len(carrying) == 6 and schedule.counts().links == 10
    assert check_allreduce(schedule, seed=83).passed


@pytest.mark.parametrize("ranks", RANKS)
def test_a_rank_sends_and_receives_at_most_two_halves_per_phase(ranks):
    for elements in (2 * ranks, 2 * ranks + 1, 97):
        counts = double_tree_schedule(ranks, elements).counts()
        half = -(-elements // 2) * 4
        if ranks == 2:
            expected = elements * 4
        elif ranks == 3:
            expected = 2 * half + (elements * 4 - half)
        else:
            expected = elements * 4 + 2 * half

        assert counts.max_rank_sent_bytes == expected, (ranks, elements)
        assert counts.max_rank_received_bytes == expected, (ranks, elements)


@pytest.mark.parametrize("ranks", RANKS)
def test_each_phase_moves_at_most_two_halves_per_rank_as_the_blog_states(ranks):
    # The NCCL 2.4 blog: "each rank will at most receive half of the data
    # twice and send half of the data twice". That holds in each phase.
    for elements in (2 * ranks, 2 * ranks + 1, 97, 98):
        schedule = double_tree_schedule(ranks, elements, 1)
        half = -(-elements // 2)
        for phase in ("reduce", "broadcast"):
            loads = [
                load
                for step, load in zip(schedule.steps, schedule.step_loads())
                if step.phase == phase
            ]
            sent = max(sum(load.sent[rank] for load in loads) for rank in range(ranks))
            received = max(
                sum(load.received[rank] for load in loads) for rank in range(ranks)
            )
            assert sent <= 2 * half and received <= 2 * half, (ranks, elements)
            if ranks >= 4 and elements % 2 == 0:
                assert sent == received == elements, (ranks, elements, phase)
