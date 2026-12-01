"""Tests that the block manager replays figures 6 to 9 of the PagedAttention paper."""

import pytest

from ai_journey.paged_kv_blocks import PagedKVError
from ai_journey.paged_kv_examples import (
    EXAMPLES,
    FIGURE_6,
    FIGURE_7,
    FIGURE_8,
    FIGURE_9,
    Operation,
    example,
    run_example,
    words_of,
)


def rows(manager, sequence):
    return [
        (entry.logical, entry.physical, entry.filled)
        for entry in manager.table(sequence).entries
    ]


def block_words(manager, item, block):
    vocabulary = item.vocabulary()
    return " ".join(vocabulary[token] for token in manager.block_slots(block))


def test_figure_6_maps_logical_blocks_0_1_2_to_physical_7_1_3():
    manager, steps = run_example(FIGURE_6)

    # After the prefill: 4 tokens in block 7 and 3 in block 1, one slot left.
    assert steps[0]["result"] == [7, 1]
    assert steps[0]["tables"][0]["entries"] == [
        {"logical": 0, "physical": 7, "filled": 4},
        {"logical": 1, "physical": 1, "filled": 3},
    ]
    # The first decode step writes into the free slot of block 1.
    assert steps[1]["result"]["allocated"] is None
    assert steps[1]["result"]["physical"] == 1
    # The second decode step finds block 1 full and takes block 3.
    assert steps[2]["result"]["allocated"] == 3
    assert rows(manager, "A") == [(0, 7, 4), (1, 1, 4), (2, 3, 1)]
    assert words_of(manager, "A", FIGURE_6.vocabulary()) == (
        "Four score and seven years ago our fathers brought".split()
    )


def test_figure_7_interleaves_two_requests_in_one_pool():
    manager, _ = run_example(FIGURE_7)

    assert rows(manager, "A") == [(0, 7, 4), (1, 1, 4), (2, 3, 1)]
    assert rows(manager, "B") == [(0, 5, 4), (1, 2, 2)]
    assert block_words(manager, FIGURE_7, 1) == "years ago our fathers"
    assert block_words(manager, FIGURE_7, 2) == "of times"
    assert block_words(manager, FIGURE_7, 3) == "brought"
    assert block_words(manager, FIGURE_7, 5) == "It was the best"
    assert block_words(manager, FIGURE_7, 7) == "Four score and seven"
    assert manager.free_list() == (0, 4, 6, 8)


def test_figure_8_copies_the_shared_last_block_once_and_drops_its_count():
    manager, steps = run_example(FIGURE_8)

    assert steps[0]["result"] == [7, 1]
    # Both samples map the prompt to blocks 7 and 1, each with a count of 2.
    assert [rows(manager, name)[0][1] for name in ("A1", "A2")] == [7, 7]
    assert manager.refcount(7) == 2
    # A1 writes first, finds a count of 2 on block 1 and gets copy 3.
    assert steps[1]["result"] == {
        "sequence": "A1",
        "position": 7,
        "physical": 3,
        "allocated": 3,
        "copied_from": 1,
    }
    # A2 then finds a count of 1 and writes into block 1 itself.
    assert steps[2]["result"]["copied_from"] is None
    assert steps[2]["result"]["physical"] == 1
    assert manager.refcount(1) == 1 and manager.refcount(3) == 1
    assert block_words(manager, FIGURE_8, 3) == "years ago our fathers"
    assert block_words(manager, FIGURE_8, 1) == "years ago our mothers"
    vocabulary = FIGURE_8.vocabulary()
    assert words_of(manager, "A1", vocabulary)[-1] == "fathers"
    assert words_of(manager, "A2", vocabulary)[-1] == "mothers"


def test_figure_9_frees_blocks_2_4_5_8_and_writes_9_to_12():
    manager, steps = run_example(FIGURE_9)

    index = next(
        number
        for number, step in enumerate(steps)
        if (step["operation"]["kind"], step["operation"]["target"]) == ("free", "c0")
    )
    tables = {
        table["sequence"]: [entry["physical"] for entry in table["entries"]]
        for table in steps[index - 1]["tables"]
    }
    # Before the new beam: all share block 0, candidates 0-2 share 0, 1, 3.
    assert tables == {
        "c0": [0, 1, 3, 5],
        "c3": [0, 2, 4, 8],
        "c1": [0, 1, 3, 6],
        "c2": [0, 1, 3, 7],
    }
    freed = steps[index]["result"] + steps[index + 1]["result"]
    assert sorted(freed) == [2, 4, 5, 8]
    assert {name: rows(manager, name) for name in ("c1", "c1b", "c2", "c2b")} == {
        "c1": [(0, 0, 4), (1, 1, 4), (2, 3, 4), (3, 6, 4), (4, 9, 1)],
        "c1b": [(0, 0, 4), (1, 1, 4), (2, 3, 4), (3, 6, 4), (4, 10, 1)],
        "c2": [(0, 0, 4), (1, 1, 4), (2, 3, 4), (3, 7, 4), (4, 11, 1)],
        "c2b": [(0, 0, 4), (1, 1, 4), (2, 3, 4), (3, 7, 4), (4, 12, 1)],
    }
    assert [manager.refcount(block) for block in (0, 1, 3, 6, 7)] == [4, 4, 4, 2, 2]
    # Section 6.3: saving = blocks saved by sharing / blocks without sharing.
    assert manager.sharing() == (9, 20)


def test_every_example_keeps_the_invariants_and_has_a_unique_name():
    assert [item.name for item in EXAMPLES] == [
        "figure-6",
        "figure-7",
        "figure-8",
        "figure-9",
        "preempt-swap",
        "preempt-recompute",
    ]
    for item in EXAMPLES:
        manager, steps = run_example(item)
        manager.check()
        assert len(steps) == len(item.operations)
        assert example(item.name) is item
    with pytest.raises(PagedKVError, match="unknown example"):
        example("figure-10")


@pytest.mark.parametrize(
    "fields",
    [
        ("compact", "A", (), ()),
        ("append", "A", ("one", "two"), ()),
        ("append", "A", (), ()),
        ("fork", "A", (), ()),
        ("free", "A", ("word",), ()),
        ("admit", "A", ("word",), ()),
        ("append", "A", ("café",), ()),
        ("append", "bad name", ("word",), ()),
        ("swap_out", "B", ("word",), ()),
        ("restore", "B", (), ("B",)),
    ],
)
def test_operations_refuse_malformed_fields(fields):
    with pytest.raises(PagedKVError):
        Operation(*fields)


def test_run_example_refuses_other_types():
    with pytest.raises(TypeError):
        run_example("figure-6")
