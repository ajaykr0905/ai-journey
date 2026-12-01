"""Tests of the ring all-reduce schedule against numpy.sum on every rank."""

import numpy
import pytest

from ai_journey.collective_ring import PHASES, ring_schedule
from ai_journey.collective_schedule import (
    CollectiveError,
    Schedule,
    check_allreduce,
    run_schedule,
    seeded_inputs,
)

RANKS = range(2, 17)


def sizes(ranks):
    """Ragged sizes around the rank count, and a few that no rank count divides."""

    return sorted({1, 2, 3, ranks - 1, ranks, ranks + 1, 2 * ranks + 3, 97, 1000})


@pytest.mark.parametrize("ranks", RANKS)
def test_every_rank_ends_with_the_numpy_sum(ranks):
    for elements in sizes(ranks):
        check = check_allreduce(ring_schedule(ranks, elements), seed=83)

        assert check.ranks_matching_sum == ranks, (ranks, elements)
        assert check.contributions_exact, (ranks, elements)


@pytest.mark.parametrize("ranks", RANKS)
def test_each_step_sends_one_chunk_from_each_rank_to_its_successor(ranks):
    schedule = ring_schedule(ranks, 2 * ranks + 3)

    assert len(schedule.steps) == 2 * (ranks - 1)
    for index, step in enumerate(schedule.steps):
        phase = PHASES[0] if index < ranks - 1 else PHASES[1]
        operation = "reduce" if phase == PHASES[0] else "copy"
        offset = 0 if phase == PHASES[0] else 1
        position = index % (ranks - 1)
        assert step.phase == phase
        assert [(t.source, t.destination) for t in step.transfers] == [
            (rank, (rank + 1) % ranks) for rank in range(ranks)
        ]
        assert [t.chunk for t in step.transfers] == [
            (rank + offset - position) % ranks for rank in range(ranks)
        ]
        assert {t.operation for t in step.transfers} == {operation}


@pytest.mark.parametrize("ranks", (2, 3, 5, 8, 12, 16))
def test_after_the_reduce_scatter_rank_r_owns_the_sum_of_chunk_r_plus_1(ranks):
    full = ring_schedule(ranks, 3 * ranks + 1)
    half = Schedule(
        algorithm=full.algorithm,
        ranks=ranks,
        elements=full.elements,
        element_bytes=full.element_bytes,
        chunks=full.chunks,
        steps=full.steps[: ranks - 1],
    )
    inputs = seeded_inputs(5, ranks, full.elements)
    values, counts = run_schedule(half, inputs)

    for rank in range(ranks):
        chunk = full.chunks[(rank + 1) % ranks]
        part = slice(chunk.start, chunk.stop)
        assert numpy.array_equal(values[rank, part], inputs[:, part].sum(axis=0))
        assert (counts[rank, :, part] == 1).all()


@pytest.mark.parametrize("ranks", RANKS)
def test_each_link_and_rank_carries_two_n_minus_one_chunks(ranks):
    for elements in sizes(ranks):
        schedule = ring_schedule(ranks, elements)
        counts = schedule.counts()
        chunk = [c.size * 4 for c in schedule.chunks]
        sent = [
            2 * elements * 4 - chunk[(rank + 1) % ranks] - chunk[(rank + 2) % ranks]
            for rank in range(ranks)
        ]

        assert counts.links == ranks
        assert counts.max_rank_sent_bytes == max(sent)
        assert counts.max_rank_received_bytes == max(sent)
        assert counts.max_link_bytes == max(sent)
        assert counts.total_bytes == sum(sent)
        for load in schedule.step_loads():
            assert sorted(load.sent) == sorted(chunk)
            assert load.critical == max(chunk)


def test_the_ring_refuses_a_bad_shape():
    with pytest.raises(CollectiveError, match="ranks"):
        ring_schedule(1, 8)
    with pytest.raises(CollectiveError, match="elements"):
        ring_schedule(4, 0)
    with pytest.raises(CollectiveError, match="element_bytes"):
        ring_schedule(4, 8, element_bytes=True)
