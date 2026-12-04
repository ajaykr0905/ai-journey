"""Tests of the per-rank model-state model of DDP and ZeRO stages 1 to 3."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.fsdp_config import FsdpLabError, load_config, parse_config
from ai_journey.fsdp_memory import (
    gigabyte_text,
    memory_rows,
    memory_section,
    paper_check,
    printed_form,
    rank_states,
)
from ai_journey.resource_accounting import DecoderSpec
from ai_journey.zero_planning import zero_stage_state

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"
STAGES = {"ddp": 0, "zero-1": 1, "zero-2": 2, "zero-3": 3}


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


@pytest.mark.parametrize("psi", [125_000_000, 1_300_000_000, 7_000_000_000, 7])
@pytest.mark.parametrize("world", [1, 3, 8, 1024])
def test_the_paper_formulas_of_section_5(config, psi, world):
    expected = {
        "ddp": Fraction(16 * psi),
        "zero-1": 4 * psi + Fraction(12 * psi, world),
        "zero-2": 2 * psi + Fraction(14 * psi, world),
        "zero-3": Fraction(16 * psi, world),
    }
    for strategy, value in expected.items():
        assert rank_states(config, strategy, psi, world).paper_bytes == value


def test_padding_to_a_multiple_of_the_world_size(config):
    row = rank_states(config, "zero-3", 125_000_000, 1024)
    assert row.shard_elements == 122_071
    assert row.padding_elements == 1024 * 122_071 - 125_000_000 == 704
    assert dict(row.family_bytes) == {
        "parameters": 2 * 122_071,
        "gradients": 2 * 122_071,
        "optimizer_states": 12 * 122_071,
    }
    assert 0 < row.padded_bytes - row.paper_bytes < 16
    even = rank_states(config, "zero-2", 70_000_000_000, 1024)
    assert even.padding_elements == 0
    assert even.padded_bytes == even.paper_bytes
    ddp = rank_states(config, "ddp", 125_000_000, 1024)
    assert (ddp.shard_elements, ddp.padding_elements) == (125_000_000, 0)


def test_one_rank_holds_sixteen_bytes_per_parameter_in_every_strategy(config):
    for strategy in STAGES:
        assert (
            rank_states(config, strategy, 7_500_000_000, 1).paper_bytes == 120 * 10**9
        )


def test_every_paper_value_reproduces_within_one_printed_unit(config):
    check = paper_check(config)
    assert check["all_within_one_unit"] is True
    assert len(check["figure_1"]) == 4 and len(check["table_1"]) == 54
    assert check["forms"] == {"exact": 34, "rounded": 16, "truncated": 8, "other": 0}
    figure = {item["strategy"]: item for item in check["figure_1"]}
    assert figure["zero-3"]["model_gigabytes"]["decimal"] == "1.875000"
    assert figure["zero-3"]["printed_form"] == "rounded"
    truncated = {
        (item["label"], item["world_size"], item["strategy"])
        for item in check["table_1"]
        if item["printed_form"] == "truncated"
    }
    assert ("1T", 64, "zero-1") in truncated and ("128B", 1024, "zero-2") in truncated


def test_printed_forms_separate_rounding_from_truncation():
    assert printed_form(Fraction(4187), "4187") == "exact"
    assert printed_form(Fraction(41250, 1000), "41.3") == "rounded"
    assert printed_form(Fraction(8375, 2), "4187") == "truncated"
    assert printed_form(Fraction(4189), "4187") == "other"


def test_a_different_k_breaks_the_paper_check():
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    states = document["model_states"]["optimizer_states"]
    states["value"] = 8
    states["parts"] = {"fp32_parameters": 4, "momentum": 2, "variance": 2}
    check = paper_check(parse_config(document))
    assert check["all_within_one_unit"] is False


@pytest.mark.parametrize("world", [3, 8, 1000])
def test_the_model_agrees_with_the_day_57_zero_planner(config, world):
    """Day 57 splits without padding, so its largest rank is the padded rank."""

    decoder = DecoderSpec(32000, 32, 4096, 32, 32, 11008)
    psi = decoder.parameter_count
    for strategy, stage in STAGES.items():
        states = zero_stage_state(
            decoder,
            stage=stage,
            world_size=world,
            parameter_dtype="float16",
            gradient_dtype="float16",
            optimizer_dtype="float32",
            optimizer_slots=2,
            master_parameter_dtype="float32",
        )
        row = rank_states(config, strategy, psi, world)
        assert max(state.total_bytes for state in states) == row.padded_bytes
        assert Fraction(sum(state.total_bytes for state in states), world) == (
            row.paper_bytes
        )


def test_the_rows_cover_every_size_world_and_strategy(config):
    rows = memory_rows(config)
    assert len(rows) == 4 * 8 * 4
    assert [(row.parameters, row.world_size, row.strategy) for row in rows[:5]] == [
        (125_000_000, 8, "ddp"),
        (125_000_000, 8, "zero-1"),
        (125_000_000, 8, "zero-2"),
        (125_000_000, 8, "zero-3"),
        (125_000_000, 16, "ddp"),
    ]
    section = memory_section(config)
    assert section["rows"][0]["label"] == "125M"
    assert "activations and activation checkpoints" in section["omitted"]
    assert gigabyte_text(config, rows[-1].paper_bytes) == "1.094"


@pytest.mark.parametrize(
    ("strategy", "psi", "world", "error"),
    [
        ("zero-4", 10, 2, FsdpLabError),
        ("ddp", True, 2, FsdpLabError),
        ("ddp", 10, 0, FsdpLabError),
        ("ddp", 10, 2.0, FsdpLabError),
    ],
)
def test_invalid_inputs_are_refused(config, strategy, psi, world, error):
    with pytest.raises(error):
        rank_states(config, strategy, psi, world)
    with pytest.raises(TypeError):
        rank_states(object(), "ddp", 10, 2)


def test_the_rule_text_stays_true_when_the_config_changes_a_count():
    """The config can declare another K or GB unit, so the rule names neither."""

    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    optimizer = document["model_states"]["optimizer_states"]
    optimizer["value"] = 8
    optimizer["parts"] = {"fp32_parameters": 4, "momentum": 2, "variance": 2}
    document["model_states"]["gigabyte_bytes"]["value"] = 1 << 30
    section = memory_section(parse_config(document))
    assert section["bytes_per_parameter"]["optimizer_states"] == 8
    assert section["rule"] == memory_section(load_config(CONFIG))["rule"]
    assert not any(
        character.isdigit() for line in section["rule"] for character in line
    )
