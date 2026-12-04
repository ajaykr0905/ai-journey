"""Tests of the per-step communication volume model of DDP and ZeRO stages."""

from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.distributed_capacity import (
    ClusterTopology,
    LinkProfile,
    ring_all_gather,
    ring_all_reduce,
    ring_reduce_scatter,
)
from ai_journey.fsdp_comm import (
    DAY57_NOTE,
    SCHEDULES,
    communication_section,
    ring_phase,
    step_volume,
    strategy_summary,
)
from ai_journey.fsdp_config import FsdpLabError, load_config
from ai_journey.resource_accounting import DecoderSpec
from ai_journey.zero_planning import zero_collective_schedule

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"
SIZES = (7, 125_000_000, 1_300_000_000, 70_000_000_000)
WORLDS = (2, 3, 8, 1000, 1024)


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


def ring(world):
    """A flat ring; the link values are placeholders, only counts are read."""

    link = LinkProfile(1.0, 1.0)
    return ClusterTopology(world, world, link, link)


@pytest.mark.parametrize("psi", SIZES)
@pytest.mark.parametrize("world", WORLDS)
def test_one_ring_phase_is_the_distributed_capacity_ring_count(psi, world):
    exact, padded = ring_phase(psi, world)
    chunk = -(-psi // world)
    assert exact == Fraction((world - 1) * psi, world)
    assert padded == (world - 1) * chunk
    assert padded == ring_reduce_scatter(psi, ring(world)).wire_bytes_per_rank
    assert padded == ring_all_gather(chunk, ring(world)).wire_bytes_per_rank
    assert 2 * padded == ring_all_reduce(psi, ring(world)).wire_bytes_per_rank


@pytest.mark.parametrize("psi", SIZES)
@pytest.mark.parametrize("world", WORLDS)
def test_stages_one_and_two_send_what_ddp_sends_and_stage_three_half_more(
    config, psi, world
):
    ddp, one, two, three = (
        step_volume(config, strategy, psi, world)
        for strategy in ("ddp", "zero-1", "zero-2", "zero-3")
    )
    assert ddp.exact_elements == Fraction(2 * (world - 1) * psi, world)
    assert one.exact_elements == two.exact_elements == ddp.exact_elements
    assert one.padded_elements == two.padded_elements == ddp.padded_elements
    assert three.exact_elements == Fraction(3, 2) * ddp.exact_elements
    assert three.padded_elements * 2 == ddp.padded_elements * 3
    assert three.factor == Fraction(3 * (world - 1), world)
    assert ddp.padded_bytes == 2 * ddp.padded_elements


def test_the_factors_go_to_the_paper_counts(config):
    summary = strategy_summary(config)
    assert [item["limit"] for item in summary] == [2, 2, 2, 3]
    assert [item["paper_factor"] for item in summary] == [2, 2, 2, 3]
    assert all(item["matches_paper"] for item in summary)
    assert summary[3]["ratio_to_ddp"]["decimal"] == "1.500000"
    large = step_volume(config, "ddp", 70_000_000_000, 1024)
    assert large.factor == Fraction(2 * 1023, 1024)
    assert 2 - large.factor == Fraction(1, 512)


def test_the_schedules_name_each_collective(config):
    assert [item.operation for item in SCHEDULES["ddp"]] == [
        "reduce_scatter",
        "all_gather",
    ]
    assert [(item.operation, item.tensor) for item in SCHEDULES["zero-3"]] == [
        ("all_gather", "parameters"),
        ("all_gather", "parameters"),
        ("reduce_scatter", "gradients"),
    ]
    assert SCHEDULES["zero-3"][1].phase == "before_backward"


def test_the_day_57_schedule_differs_for_stages_one_and_three():
    """Day 57 counts other schedules for stages 1 and 3, so the totals differ."""

    decoder = DecoderSpec(32, 2, 16, 4, 2, 32)
    phases = {}
    for stage in range(4):
        steps = zero_collective_schedule(
            decoder,
            stage=stage,
            world_size=4,
            parameter_dtype="float16",
            gradient_dtype="float16",
        )
        phases[stage] = sum(
            2 if step.operation == "all_reduce" else 1 for step in steps
        )
    assert phases == {0: 2, 1: 3, 2: 2, 3: 2}
    ours = {stage: len(SCHEDULES[key]) for stage, key in enumerate(SCHEDULES)}
    assert ours == {0: 2, 1: 2, 2: 2, 3: 3}
    assert "ZeroRedundancyOptimizer" in DAY57_NOTE


def test_one_rank_sends_nothing(config):
    alone = step_volume(config, "zero-3", 125_000_000, 1)
    assert (alone.exact_elements, alone.padded_elements) == (0, 0)


def test_the_section_covers_every_size_world_and_strategy(config):
    section = communication_section(config)
    assert len(section["rows"]) == 4 * 8 * 4
    assert section["all_match_paper"] is True
    first = section["rows"][0]
    assert (first["label"], first["world_size"], first["strategy"]) == (
        "125M",
        8,
        "ddp",
    )
    assert first["padded_bytes"] == 2 * 2 * 7 * 15_625_000
    assert len(section["derivation"]) == 5


@pytest.mark.parametrize(
    ("strategy", "psi", "world"),
    [("zero-4", 10, 2), ("ddp", True, 2), ("ddp", 10, 0), ("ddp", 10, 1 << 21)],
)
def test_invalid_inputs_are_refused(config, strategy, psi, world):
    with pytest.raises(FsdpLabError):
        step_volume(config, strategy, psi, world)
    with pytest.raises(TypeError):
        step_volume(object(), "ddp", 10, 2)
