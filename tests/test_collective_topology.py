"""Tests of the declared topology model: its step prices and its table."""

from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.collective_config import load_config
from ai_journey.collective_cost import crossover
from ai_journey.collective_double_tree import double_tree_schedule
from ai_journey.collective_metrics import gigabytes
from ai_journey.collective_ring import ring_schedule
from ai_journey.collective_schedule import CollectiveError
from ai_journey.collective_topology import (
    Placement,
    fastest,
    placement,
    placements,
    predict_message,
    prediction_mapping,
)
from ai_journey.collective_tree import tree_schedule

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-83-collective-model.json")
A100 = CONFIG.system("a100-nvswitch-hdr")
H100 = CONFIG.system("h100-nvswitch-ndr")
GIB = 1 << 30


def where(system, nodes):
    return placement(system, CONFIG.latency, nodes)


def test_one_node_prices_a_step_at_nvlink_and_more_nodes_at_the_network():
    one = where(A100, 1)
    two = where(A100, 2)

    assert (one.ranks, one.link) == (8, "nvlink")
    assert one.model.alpha_seconds == Fraction(6, 10**7)
    assert one.model.beta_seconds_per_byte == Fraction(1, 300 * 10**9)
    assert (two.ranks, two.link) == (16, "network")
    assert two.model.alpha_seconds == Fraction(27, 10**7)
    # The eight HDR ports give 200 GB/s, below the 300 GB/s of NVLink.
    assert two.model.beta_seconds_per_byte == Fraction(1, 200 * 10**9)
    assert where(H100, 1).model.beta_seconds_per_byte == Fraction(1, 450 * 10**9)
    assert where(H100, 16).model.beta_seconds_per_byte == Fraction(1, 400 * 10**9)
    assert where(H100, 16).ranks == 128


def test_a_one_node_ring_of_one_gibibyte_matches_the_hand_count():
    ring = predict_message(where(A100, 1), GIB, 4)[0]
    critical = 14 * (GIB // 4 // 8) * 4

    assert (ring.algorithm, ring.steps, ring.critical_bytes) == ("ring", 14, critical)
    assert ring.seconds == 14 * Fraction(6, 10**7) + Fraction(critical, 300 * 10**9)
    assert ring.busbw == Fraction(GIB) / ring.seconds * Fraction(14, 8)
    assert 299 < gigabytes(ring.busbw) < 300


@pytest.mark.parametrize("system", (A100, H100))
def test_the_trees_win_small_messages_and_the_ring_wins_large_ones(system):
    for nodes in CONFIG.node_counts:
        point = where(system, nodes)
        small = predict_message(point, 1024, 4)
        large = predict_message(point, GIB, 4)
        assert fastest(small).algorithm == "double_tree"
        assert fastest(large).algorithm == "ring"
        # The ring never beats the busbw bound that its slowest link sets.
        limit = gigabytes(1 / point.model.beta_seconds_per_byte)
        assert gigabytes(large[0].busbw) < limit


def test_the_one_node_crossover_falls_between_two_table_sizes():
    point = where(A100, 1)
    size = crossover(point.ranks, point.model).message_bytes

    # 8 alpha / ((F(8) - 2 * 7 / 8) beta) = 8 x 0.6 us x 300 GB/s / 3.25.
    assert size == Fraction(8 * 6 * 300 * 10**2 * 4, 13)
    assert 256 * 1024 < size < 512 * 1024
    assert fastest(predict_message(point, 256 * 1024, 4)).algorithm == "double_tree"
    assert fastest(predict_message(point, 512 * 1024, 4)).algorithm == "ring"


@pytest.mark.parametrize("ranks", (16, 32, 64))
def test_every_ring_step_crosses_nodes_but_some_tree_steps_do_not(ranks):
    def crosses(step):
        return any(t.source // 8 != t.destination // 8 for t in step.transfers)

    assert all(crosses(step) for step in ring_schedule(ranks, ranks).steps)
    assert not all(crosses(step) for step in tree_schedule(ranks, ranks).steps)
    assert not all(crosses(step) for step in double_tree_schedule(ranks, ranks).steps)


def test_the_table_covers_every_placement_size_and_algorithm():
    table = prediction_mapping(CONFIG)
    rows = table["placements"]

    assert table["model"] is True and table["measured"] is False
    assert [(row["system"], row["nodes"]) for row in rows] == [
        (system.key, nodes) for system in CONFIG.systems for nodes in CONFIG.node_counts
    ]
    for row in rows:
        assert [item["message_bytes"] for item in row["messages"]] == list(
            CONFIG.message_bytes
        )
        for message in row["messages"]:
            assert [item["algorithm"] for item in message["algorithms"]] == [
                "ring",
                "tree",
                "double_tree",
            ]
        assert [item["tree_algorithm"] for item in row["crossovers"]] == [
            "tree",
            "double_tree",
        ]
    assert len(placements(CONFIG)) == 10


def test_the_model_refuses_bad_inputs():
    with pytest.raises(TypeError):
        placement("a100", CONFIG.latency, 1)
    with pytest.raises(CollectiveError, match="nodes"):
        where(A100, 0)
    with pytest.raises(CollectiveError, match="whole elements"):
        predict_message(where(A100, 1), 1026, 4)
    with pytest.raises(CollectiveError, match="NVLink"):
        Placement("a100", 2, 16, "nvlink", where(A100, 1).model)
    with pytest.raises(TypeError):
        prediction_mapping({"name": "day-83"})
