"""Tests of the exact step executor, its write rules and its counts."""

import numpy
import pytest

from ai_journey.collective_schedule import (
    MAX_CELLS,
    Chunk,
    CollectiveError,
    Schedule,
    Step,
    Transfer,
    check_allreduce,
    int64_sha256,
    partition,
    run_schedule,
    seeded_inputs,
)


def transfer(source, destination, chunk, operation, chunks):
    return Transfer(
        source=source,
        destination=destination,
        chunk=chunk,
        start=chunks[chunk].start,
        stop=chunks[chunk].stop,
        operation=operation,
    )


def exchange(elements=5, element_bytes=4):
    """Two ranks swap halves: the n = 2 ring, written by hand."""

    chunks = partition(elements, 2)
    return Schedule(
        algorithm="hand_exchange",
        ranks=2,
        elements=elements,
        element_bytes=element_bytes,
        chunks=chunks,
        steps=(
            Step(
                "reduce_scatter",
                (
                    transfer(0, 1, 0, "reduce", chunks),
                    transfer(1, 0, 1, "reduce", chunks),
                ),
            ),
            Step(
                "all_gather",
                (
                    transfer(0, 1, 1, "copy", chunks),
                    transfer(1, 0, 0, "copy", chunks),
                ),
            ),
        ),
    )


@pytest.mark.parametrize(("elements", "parts"), [(10, 4), (3, 5), (64, 8), (1, 1)])
def test_partition_splits_like_array_split(elements, parts):
    chunks = partition(elements, parts)
    sizes = [chunk.size for chunk in chunks]

    assert sizes == [len(part) for part in numpy.array_split(range(elements), parts)]
    assert chunks[0].start == 0 and chunks[-1].stop == elements
    assert max(sizes) - min(sizes) <= 1


def test_the_hand_exchange_reduces_exactly_and_counts_its_bytes():
    schedule = exchange()
    check = check_allreduce(schedule, seed=83)
    loads = schedule.step_loads()

    assert check.passed
    assert check.ranks_matching_sum == 2 and check.contributions_exact
    inputs = seeded_inputs(83, 2, 5)
    assert check.input_sha256 == int64_sha256(inputs)
    assert check.sum_sha256 == int64_sha256(inputs.sum(axis=0))
    # Chunk 0 holds 3 elements and chunk 1 holds 2, at 4 bytes each.
    assert [load.sent for load in loads] == [(12, 8), (8, 12)]
    assert [load.received for load in loads] == [(8, 12), (12, 8)]
    assert [load.critical for load in loads] == [12, 12]
    assert loads[0].links == ((0, 1, 12), (1, 0, 8))
    counts = schedule.counts()
    assert counts.to_mapping() == {
        "steps": 2,
        "critical_bytes": 24,
        "total_bytes": 40,
        "max_rank_sent_bytes": 20,
        "max_rank_received_bytes": 20,
        "max_link_bytes": 20,
        "links": 2,
    }
    assert schedule.message_bytes == 20


def test_a_missing_step_leaves_contributions_missing():
    full = exchange()
    partial = Schedule(
        algorithm=full.algorithm,
        ranks=2,
        elements=full.elements,
        element_bytes=4,
        chunks=full.chunks,
        steps=full.steps[:1],
    )
    values, counts = run_schedule(partial, seeded_inputs(1, 2, 5))

    assert not check_allreduce(partial, 1).passed
    # After the reduce-scatter step, rank 1 owns chunk 0 and rank 0 owns chunk 1.
    assert (counts[1, :, 0:3] == 1).all() and (counts[0, :, 3:5] == 1).all()
    assert (counts[0, 1, 0:3] == 0).all()
    assert values.shape == (2, 5)


def test_a_doubled_reduction_counts_twice():
    chunks = partition(4, 1)
    doubled = Schedule(
        algorithm="doubled",
        ranks=2,
        elements=4,
        element_bytes=4,
        chunks=chunks,
        steps=(
            Step("reduce", (transfer(0, 1, 0, "reduce", chunks),)),
            Step("reduce", (transfer(0, 1, 0, "reduce", chunks),)),
            Step("broadcast", (transfer(1, 0, 0, "copy", chunks),)),
        ),
    )
    _, counts = run_schedule(doubled, seeded_inputs(2, 2, 4))

    assert (counts[0, 0] == 2).all() and (counts[0, 1] == 1).all()
    assert not check_allreduce(doubled, 2).contributions_exact


def test_two_reductions_may_share_a_range_but_a_copy_may_not():
    chunks = partition(6, 1)
    shared = Step(
        "reduce",
        (transfer(1, 0, 0, "reduce", chunks), transfer(2, 0, 0, "reduce", chunks)),
    )
    values, counts = run_schedule(
        Schedule("shared", 3, 6, 4, chunks, (shared,)), seeded_inputs(3, 3, 6)
    )
    inputs = seeded_inputs(3, 3, 6)
    assert numpy.array_equal(values[0], inputs.sum(axis=0))
    assert (counts[0] == 1).all()
    clash = Step(
        "broadcast",
        (transfer(1, 0, 0, "copy", chunks), transfer(2, 0, 0, "reduce", chunks)),
    )
    with pytest.raises(CollectiveError, match="overlaps"):
        Schedule("clash", 3, 6, 4, chunks, (clash,))


def test_a_transfer_of_an_empty_chunk_still_names_its_link():
    # One element in two chunks leaves chunk 1 empty. Its transfer from rank 1
    # to rank 2 moves 0 bytes, but the loads list that link and counts() counts it.
    chunks = partition(1, 2)
    up = Step(
        "reduce",
        (
            transfer(1, 0, 0, "reduce", chunks),
            transfer(2, 0, 0, "reduce", chunks),
            transfer(1, 2, 1, "reduce", chunks),
        ),
    )
    down = Step(
        "broadcast",
        (transfer(0, 1, 0, "copy", chunks), transfer(0, 2, 0, "copy", chunks)),
    )
    schedule = Schedule("empty_chunk", 3, 1, 4, chunks, (up, down))
    loads = schedule.step_loads()
    carrying = {(s, d) for load in loads for s, d, size in load.links if size}

    assert check_allreduce(schedule, seed=83).passed
    assert loads[0].links == ((1, 0, 4), (1, 2, 0), (2, 0, 4))
    assert schedule.counts().links == 5 and len(carrying) == 4
    assert (1, 2) not in carrying


def one_step(item):
    return (Step("reduce", (item,)),)


def test_the_schedule_refuses_bad_shapes_and_transfers():
    chunks = partition(4, 2)
    good = one_step(transfer(0, 1, 0, "reduce", chunks))
    with pytest.raises(CollectiveError, match="another rank"):
        Transfer(1, 1, 0, 0, 2, "reduce")
    with pytest.raises(CollectiveError, match="operation"):
        Transfer(0, 1, 0, 0, 2, "add")
    with pytest.raises(CollectiveError, match="source"):
        Transfer(True, 1, 0, 0, 2, "reduce")
    with pytest.raises(CollectiveError, match="at least one transfer"):
        Step("reduce", ())
    with pytest.raises(CollectiveError, match="out of range"):
        Schedule("x", 2, 4, 4, chunks, one_step(Transfer(0, 2, 0, 0, 2, "reduce")))
    with pytest.raises(CollectiveError, match="whole chunk"):
        Schedule("x", 2, 4, 4, chunks, one_step(Transfer(0, 1, 0, 0, 1, "reduce")))
    with pytest.raises(CollectiveError, match="cover every element"):
        Schedule("x", 2, 5, 4, chunks, good)
    with pytest.raises(CollectiveError, match="index order"):
        Schedule("x", 2, 4, 4, (Chunk(1, 0, 2), Chunk(0, 2, 4)), good)
    with pytest.raises(CollectiveError, match="ranks"):
        Schedule("x", 1, 4, 4, chunks, good)
    with pytest.raises(CollectiveError, match="algorithm"):
        Schedule("Ring!", 2, 4, 4, chunks, good)


def test_a_run_refuses_wrong_inputs_and_oversized_counts():
    schedule = exchange()
    with pytest.raises(CollectiveError, match="int64"):
        run_schedule(schedule, numpy.zeros((2, 5), dtype=numpy.float64))
    with pytest.raises(CollectiveError, match="int64"):
        run_schedule(schedule, numpy.zeros((3, 5), dtype=numpy.int64))
    with pytest.raises(TypeError):
        run_schedule("schedule", numpy.zeros((2, 5), dtype=numpy.int64))
    big = exchange(elements=MAX_CELLS // 4 + 1)
    with pytest.raises(CollectiveError, match="at most"):
        run_schedule(big, numpy.zeros((2, big.elements), dtype=numpy.int64))
    with pytest.raises(CollectiveError, match="seed"):
        seeded_inputs(-1, 2, 5)


def test_an_oversized_check_fails_before_it_draws_any_input(monkeypatch):
    # Two ranks of 2**30 elements would need 16 GiB of inputs alone.
    def no_draw(*args, **kwargs):
        raise AssertionError("the inputs must not be drawn")

    monkeypatch.setattr(numpy.random, "default_rng", no_draw)
    with pytest.raises(CollectiveError, match="at most"):
        check_allreduce(exchange(elements=1 << 30), seed=1)
    with pytest.raises(CollectiveError, match="at most"):
        seeded_inputs(1, 2, 1 << 30)
    with pytest.raises(TypeError):
        check_allreduce("schedule", seed=1)
