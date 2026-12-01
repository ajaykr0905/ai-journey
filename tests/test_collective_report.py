"""Tests of the sealed Day 83 report: its sections, its seal and its boundary."""

from pathlib import Path

import pytest

from ai_journey import collective_report
from ai_journey.collective_config import load_config
from ai_journey.collective_double_tree import (
    double_tree_schedule,
    nccl_double_tree,
    tree_roles,
)
from ai_journey.collective_report import (
    DIGEST_FIELD,
    ELEMENTS,
    RANKS,
    CollectiveCheckError,
    build_report,
    report_digest,
    seal_report,
)
from ai_journey.collective_ring import ring_schedule
from ai_journey.collective_schedule import AllReduceCheck, CollectiveError
from ai_journey.collective_topology import prediction_mapping
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-83-collective-model.json")


@pytest.fixture(scope="module")
def sealed():
    return seal_report(build_report(CONFIG))


def floats(value):
    if isinstance(value, float):
        return 1
    if isinstance(value, dict):
        return sum(floats(item) for item in value.values())
    if isinstance(value, list):
        return sum(floats(item) for item in value)
    return 0


def test_the_report_counts_every_check_and_states_its_boundary(sealed):
    summary = sealed["summary"]

    assert summary["simulated_cases"] == 3 * len(RANKS) * len(ELEMENTS) == 315
    assert summary["cases_matching_numpy_sum"] == 315
    assert summary["cases_matching_formula"] == 315
    assert summary["ranks_where_no_rank_is_a_node_in_both_trees"] == list(
        range(2, 17, 2)
    )
    assert summary["ranks_where_a_rank_is_a_node_in_both_trees"] == list(
        range(3, 17, 2)
    )
    assert summary["fastest_at_smallest_message"] == {
        "ring": 0,
        "tree": 0,
        "double_tree": 10,
    }
    assert summary["fastest_at_largest_message"]["ring"] == 10
    assert (summary["placements"], summary["predictions"]) == (10, 630)
    boundary = sealed["evidence_boundary"]
    assert boundary["simulated_on_cpu"] is True
    assert boundary["nccl_used"] is False and boundary["timed"] is False
    assert boundary["infiniband_used"] is False and boundary["multi_node"] is False
    assert boundary["prediction_is_model"] is True
    assert "nothing was timed" in boundary["statement"]
    assert sealed[DIGEST_FIELD] == report_digest(sealed)
    assert floats(sealed) == 0
    assert len(canonical_json_bytes(sealed)) < 4 * 1024 * 1024


def test_two_builds_give_the_same_bytes(sealed):
    again = seal_report(build_report(CONFIG))

    assert canonical_json_bytes(again) == canonical_json_bytes(sealed)


def test_the_sections_come_from_the_simulator_and_the_model(sealed):
    ring, _, double = sealed["examples"]

    assert ring["steps"] == ring_schedule(4, 10).steps_mapping()
    assert double["steps"] == double_tree_schedule(4, 10).steps_mapping()
    assert double["trees"] == [tree.to_mapping() for tree in nccl_double_tree(4)]
    assert sealed["trees"][1]["roles"] == tree_roles(3).to_mapping()
    assert sealed["prediction"] == prediction_mapping(CONFIG)
    assert sealed["config"] == CONFIG.to_mapping()
    assert sealed["config_sha256"] == canonical_sha256(CONFIG.to_mapping())
    factors = {row["ranks"]: row["ring_send_factor"] for row in sealed["metrics"]}
    assert all(
        factors[n] == row["busbw_factor"] for n, row in zip(RANKS, sealed["metrics"])
    )


def test_a_check_that_misses_numpy_sum_stops_the_build(monkeypatch):
    def failing(schedule, seed):
        return AllReduceCheck(
            schedule.algorithm,
            schedule.ranks,
            schedule.elements,
            seed,
            "0" * 64,
            "0" * 64,
            schedule.ranks - 1,
            True,
        )

    monkeypatch.setattr(collective_report, "check_allreduce", failing)
    # A failed check has its own type, so that the CLI can exit 1 for it.
    with pytest.raises(CollectiveCheckError, match="did not match numpy.sum"):
        build_report(CONFIG)
    assert issubclass(CollectiveCheckError, CollectiveError)


def test_the_report_refuses_bad_inputs(sealed):
    with pytest.raises(TypeError):
        build_report(CONFIG.to_mapping())
    with pytest.raises(CollectiveError, match="already sealed"):
        seal_report(sealed)
    with pytest.raises(TypeError):
        report_digest([1, 2])
