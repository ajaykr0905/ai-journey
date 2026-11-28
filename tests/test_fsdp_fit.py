"""Tests of the where-each-fits table for DDP, FSDP and RPC."""

import json
import re
from pathlib import Path

import pytest

from ai_journey.fsdp_config import load_config, parse_config
from ai_journey.fsdp_fit import (
    approach_rows,
    fit_section,
    size_decisions,
    smallest_world,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"
SPEED = re.compile(r"\b(fast|faster|speed|throughput|latency|bandwidth|efficien\w*)\b")


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


def test_the_declared_sizes_get_ddp_or_the_smallest_fsdp_world(config):
    decisions = {row["label"]: row for row in size_decisions(config)}
    assert [
        decisions[label]["decision"] for label in ("125M", "1.3B", "7B", "70B")
    ] == [
        "DDP",
        "DDP",
        "FSDP",
        "FSDP",
    ]
    assert decisions["1.3B"]["replica_bytes"] == 20_800_000_000
    assert decisions["7B"]["smallest_world_size"] == {
        "zero-1": 32,
        "zero-2": 8,
        "zero-3": 8,
    }
    assert decisions["70B"]["smallest_world_size"] == {
        "zero-1": None,
        "zero-2": None,
        "zero-3": 64,
    }
    assert not any(row["rpc_selected"] for row in decisions.values())


def test_a_smaller_device_moves_a_size_from_ddp_to_fsdp():
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["fit"]["device_memory"]["value"] = 16_000_000_000
    smaller = parse_config(document)
    decision = {row["label"]: row for row in size_decisions(smaller)}["1.3B"]
    assert decision["decision"] == "FSDP"
    assert decision["smallest_world_size"]["zero-3"] == 8
    assert smallest_world(smaller, "zero-3", 70_000_000_000) == 128


def test_a_size_too_large_for_every_declared_world_gets_none():
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["fit"]["device_memory"]["value"] = 1_000_000
    tiny = parse_config(document)
    assert {row["decision"] for row in size_decisions(tiny)} == {"none"}


def test_each_row_cites_its_declared_rule(config):
    rows = approach_rows(config)
    assert [row["approach"] for row in rows] == ["DDP", "FSDP", "RPC"]
    assert "fits in a single GPU" in rows[0]["rule"]["states"]
    assert "cannot fit on one GPU" in rows[1]["rule"]["states"]
    assert "split across several machines" in rows[2]["rule"]["states"]
    assert rows[2]["decided_by"].endswith("the memory model cannot select RPC")
    for row in rows:
        assert row["rule"]["status"] == "declared"


def test_no_row_makes_a_speed_claim(config):
    section = fit_section(config)
    texts = [
        value
        for row in section["rows"]
        for key, value in row.items()
        if key not in ("approach", "rule")
    ]
    assert texts and not any(SPEED.search(text) for text in texts)
    assert "No row makes a speed claim." in section["boundary"]
    topics = [note["topic"] for note in section["notes"]]
    assert "gradient_bucketing" in topics and "rpc_status" in topics


def test_the_table_needs_a_config():
    with pytest.raises(TypeError):
        approach_rows(object())
    with pytest.raises(TypeError):
        size_decisions(object())


def test_no_row_names_a_byte_count_that_the_config_declares():
    """The config can declare other bytes per parameter, so no row names a count."""

    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    optimizer = document["model_states"]["optimizer_states"]
    optimizer["value"] = 8
    optimizer["parts"] = {"fp32_parameters": 4, "momentum": 2, "variance": 2}
    rows = approach_rows(parse_config(document))
    assert rows == approach_rows(load_config(CONFIG))
    for row in rows:
        for key, text in row.items():
            if key not in ("approach", "rule"):
                assert not re.search(r"\d+ bytes", text), (row["approach"], key)
