"""Tests that busbw takes its factor from the simulated ring's own byte counts."""

import re
from fractions import Fraction

import pytest

from ai_journey import collective_metrics
from ai_journey.collective_cost import AlphaBeta, cost_counts, fanout_sum
from ai_journey.collective_metrics import (
    NCCL_TESTS_SOURCE,
    algbw,
    busbw,
    busbw_factor,
    gigabytes,
    ring_send_factor,
)
from ai_journey.collective_ring import ring_schedule
from ai_journey.collective_schedule import CollectiveError
from ai_journey.collective_tree import tree_schedule

LINK = AlphaBeta.from_link(Fraction(2), Fraction(300))


@pytest.mark.parametrize("ranks", range(2, 17))
def test_the_busbw_factor_is_the_share_that_a_ring_rank_sends(ranks):
    for multiple in (1, 6, 25):
        schedule = ring_schedule(ranks, ranks * multiple)
        assert ring_send_factor(schedule) == busbw_factor(ranks)
    # A ragged buffer makes one rank send a little more than the factor.
    ragged = ring_send_factor(ring_schedule(ranks, 2 * ranks + 3))
    assert busbw_factor(ranks) <= ragged < busbw_factor(ranks) + Fraction(2, ranks)


@pytest.mark.parametrize("ranks", (2, 4, 8, 16))
def test_a_ring_at_link_rate_reports_the_link_rate_as_busbw(ranks):
    elements = ranks * 1024
    counts = cost_counts("ring", ranks, elements)
    # Only the beta term: the ring moves its bytes at the link rate.
    seconds = counts.critical_bytes * LINK.beta_seconds_per_byte
    message = elements * 4

    assert gigabytes(busbw(message, seconds, ranks)) == 300
    assert algbw(message, seconds) == busbw(message, seconds, ranks) / busbw_factor(
        ranks
    )
    # With alpha, the same ring reports less than the link rate.
    assert gigabytes(busbw(message, counts.seconds(LINK), ranks)) < 300


@pytest.mark.parametrize("ranks", (4, 8, 16))
def test_a_tree_run_reports_busbw_as_the_ring_rate_it_would_need(ranks):
    elements = 2 * ranks * 512
    for algorithm, coefficient in (
        ("tree", 2 * fanout_sum(ranks)),
        ("double_tree", fanout_sum(ranks)),
    ):
        counts = cost_counts(algorithm, ranks, elements)
        seconds = counts.critical_bytes * LINK.beta_seconds_per_byte
        rate = gigabytes(busbw(elements * 4, seconds, ranks))
        assert rate == 300 * busbw_factor(ranks) / coefficient
    assert tree_schedule(ranks, 8).algorithm == "tree"


def test_the_metrics_refuse_bad_inputs():
    with pytest.raises(CollectiveError, match="positive Fraction"):
        algbw(1024, 0.5)
    with pytest.raises(CollectiveError, match="positive Fraction"):
        algbw(1024, Fraction(0))
    with pytest.raises(CollectiveError, match="message_bytes"):
        algbw(0, Fraction(1))
    with pytest.raises(CollectiveError, match="ranks"):
        busbw_factor(1)
    with pytest.raises(CollectiveError, match="ring Schedule"):
        ring_send_factor(tree_schedule(4, 8))
    with pytest.raises(CollectiveError, match="rate"):
        gigabytes(Fraction(-1))


def test_the_nccl_tests_source_pins_the_commit_that_the_docstring_names():
    named = re.search(r"master\s+at\s+([0-9a-f]{8})", collective_metrics.__doc__)[1]
    commit = NCCL_TESTS_SOURCE.split("/")[5]

    assert re.fullmatch(r"[0-9a-f]{40}", commit), NCCL_TESTS_SOURCE
    assert commit.startswith(named)
    assert NCCL_TESTS_SOURCE.endswith("/src/all_reduce.cu")
