"""Tests of the conservation law check of the priority classes lab."""

from fractions import Fraction

import pytest

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_draws import DispatchError
from ai_journey.priority_classes import BATCH, INTERACTIVE, request_classes
from ai_journey.priority_conservation import conservation_block, weighted_mean_wait
from ai_journey.priority_metrics import mean_wait
from ai_journey.priority_queue import FIFO, STRICT, WEIGHTED, run_priority

SEED = 1221
INT, B = INTERACTIVE, BATCH


def runs(count=2000, p=Fraction(1, 3), share=50):
    arrivals = arrival_times(SEED, count, 1000, p)
    services = tuple(4000 + (index * 7919) % 8000 for index in range(count))
    classes = request_classes(SEED, count, share)
    return [
        run_priority(arrivals, services, classes, 4, FIFO),
        run_priority(arrivals, services, classes, 4, STRICT),
        run_priority(arrivals, services, classes, 4, WEIGHTED, weight=4),
    ]


def test_the_weighted_mean_wait_weights_each_class_by_its_work():
    run = run_priority([0, 1, 2, 3], [10, 20, 10, 20], [B, B, INT, INT], 1, STRICT)

    assert weighted_mean_wait(run) == (30 * Fraction(25, 2) + 30 * Fraction(39, 2)) / 60


def test_the_law_holds_within_the_noise_while_the_class_waits_move():
    found = runs()
    block = conservation_block(found, Fraction(1, 20))

    assert block["holds"] is True
    assert [item["policy"] for item in block["weighted_mean_wait_ns"]] == [
        "fifo",
        "strict",
        "weighted-4",
    ]
    assert Fraction(block["relative_spread"]) <= Fraction(1, 20)
    assert mean_wait(found[1], INT) < mean_wait(found[0], INT) / 2
    assert mean_wait(found[1], B) > mean_wait(found[0], B)


def test_the_law_fails_when_the_tolerance_is_below_the_spread():
    found = runs()
    spread = Fraction(conservation_block(found, Fraction(1))["relative_spread"])

    assert spread > 0
    assert conservation_block(found, spread / 2)["holds"] is False


def test_the_check_needs_fifo_first_and_one_input():
    found = runs(200)
    other = runs(200, share=20)

    with pytest.raises(DispatchError, match="fifo"):
        conservation_block(found[1:], Fraction(1, 20))
    with pytest.raises(DispatchError, match="one input"):
        conservation_block([found[0], other[1]], Fraction(1, 20))
