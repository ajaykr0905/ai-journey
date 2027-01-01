"""Tests of the class blocks of the priority classes lab."""

from fractions import Fraction

from ai_journey.priority_classes import BATCH, INTERACTIVE
from ai_journey.priority_metrics import ALL, GROUPS, class_blocks, mean_wait
from ai_journey.priority_queue import FIFO, STRICT, run_priority

INT, B = INTERACTIVE, BATCH
PERCENTILES = ("50", "99")


def small():
    return run_priority([0, 1, 2, 3], [10, 20, 10, 20], [B, B, INT, INT], 1, STRICT)


def test_each_block_counts_the_requests_and_the_work_of_its_class():
    blocks = {block["class"]: block for block in class_blocks(small(), PERCENTILES)}

    assert tuple(blocks) == GROUPS == (INT, B, ALL)
    assert blocks[INT]["requests"] == 2 and blocks[INT]["work_ns"] == 30
    assert blocks[B]["requests"] == 2 and blocks[B]["work_ns"] == 30
    assert blocks[ALL]["requests"] == 4 and blocks[ALL]["work_ns"] == 60


def test_the_block_gives_the_mean_the_longest_wait_and_the_percentiles():
    run = small()
    blocks = {block["class"]: block for block in class_blocks(run, PERCENTILES)}

    assert run.starts == (0, 40, 10, 20)
    assert blocks[B]["mean_wait_ns"] == "19.5"
    assert blocks[B]["max_wait_ns"] == 39
    assert blocks[B]["waited"] == 1
    assert blocks[INT]["mean_wait_ns"] == "12.5"
    assert blocks[INT]["percentiles"][-1] == {
        "percentile": "99",
        "is_maximum": True,
        "wait_ns": 17,
        "sojourn_ns": 37,
    }
    assert mean_wait(run, ALL) == Fraction(8 + 17 + 0 + 39, 4)


def test_the_all_block_of_fifo_has_the_mean_wait_of_each_request():
    run = run_priority([0, 0, 0], [10, 10, 10], [INT, B, INT], 1, FIFO)

    (block,) = [item for item in class_blocks(run, PERCENTILES) if item["class"] == ALL]
    assert block["mean_wait_ns"] == "10.0"
    assert block["max_wait_ns"] == 20
