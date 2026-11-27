"""Tests of the strict loader of the declared Day 83 topology inputs."""

import copy
import json
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.collective_config import (
    INFINIBAND_RATES,
    config_sha256,
    load_config,
    parse_config,
    read_config,
)
from ai_journey.collective_schedule import CollectiveError
from ai_journey.kernel_launch_io import canonical_sha256

ROOT = Path(__file__).resolve().parents[1]
PINNED = ROOT / "config/day-83-collective-model.json"


def pinned():
    return json.loads(PINNED.read_bytes())


def test_the_pinned_file_round_trips_without_a_default():
    config = load_config(PINNED)

    assert config.to_mapping() == pinned()
    assert config.name == "day-83-collective-model"
    assert config.node_counts == (1, 2, 4, 8, 16)
    assert config.message_bytes == tuple(1 << power for power in range(10, 31))
    assert config.element_bytes == 4


def test_the_declared_rates_give_the_model_rates():
    config = load_config(PINNED)
    a100 = config.system("a100-nvswitch-hdr")
    h100 = config.system("h100-nvswitch-ndr")

    assert (a100.nvlink_links_per_gpu, h100.nvlink_links_per_gpu) == (12, 18)
    assert a100.nvlink_bytes_per_second == 300 * 10**9
    assert h100.nvlink_bytes_per_second == 450 * 10**9
    assert a100.port_bytes_per_second == 25 * 10**9
    assert h100.port_bytes_per_second == 50 * 10**9
    assert a100.node_network_bytes_per_second == 200 * 10**9
    assert h100.node_network_bytes_per_second == 400 * 10**9
    assert (a100.gpus_per_node, a100.ports_per_node) == (8, 8)
    assert config.latency.nvlink == Fraction(3, 5)
    assert config.latency.network == Fraction(27, 10)
    assert INFINIBAND_RATES == {"HDR": 200, "NDR": 400}


def test_every_input_is_declared_and_cites_an_https_page():
    raw = pinned()
    inputs = list(raw["latency"].values())
    for system in raw["systems"]:
        inputs += [value for value in system.values() if isinstance(value, dict)]

    assert len(inputs) == 2 + 2 * 7
    assert {item["status"] for item in inputs} == {"declared"}
    assert {item["source"] for item in inputs} == set(raw["sources"])
    for source in raw["sources"].values():
        assert source["url"].startswith("https://")
        assert source["read_on"] == "2026-11-27"
    statement = raw["statement"]
    assert "declared input" in statement and "is a model" in statement
    assert "No value is a measurement" in statement


def test_read_config_returns_the_file_bytes_and_their_own_digest():
    payload, config = read_config(PINNED)

    assert payload == PINNED.read_bytes()
    assert len(config_sha256(payload)) == 64
    # A report hashes the canonical mapping instead, so the file layout
    # cannot change it, and the two digests differ for this file.
    assert config_sha256(payload) != canonical_sha256(config.to_mapping())
    with pytest.raises(TypeError):
        config_sha256("text")


def set_path(mapping, path, value):
    target = mapping
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


def a100(field):
    return ("systems", 0, field)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    (
        (("extra",), 1, "fields mismatch"),
        ((*a100("nvlink_links_per_gpu"), "value"), True, "integer or a decimal"),
        ((*a100("nvlink_links_per_gpu"), "value"), "12", "must be an integer"),
        ((*a100("nvlink_links_per_gpu"), "value"), 11, "links x link rate"),
        ((*a100("nvlink_gpu_gb_per_second"), "value"), "600.0", "canonical decimal"),
        ((*a100("nvswitch_gpu_to_gpu_gb_per_second"), "value"), "300", "NVSwitch"),
        ((*a100("port_gbit_per_second"), "value"), "400", "HDR names"),
        ((*a100("gpus_per_node"), "value"), 4, "8 GPUs per node"),
        ((*a100("ports_per_node"), "status"), "measured", "status"),
        ((*a100("ports_per_node"), "source"), "nowhere", "lacks"),
        (a100("infiniband_rate"), "EDR", "infiniband_rate"),
        (("sources", "a100-product", "url"), "http://example.com", "https"),
        (("sources", "a100-product", "read_on"), "27-11-2026", "YYYY-MM-DD"),
        (("node_counts",), [2, 4], "starting at one node"),
        (("message_bytes",), [1026], "whole elements"),
        (("message_bytes",), [4096, 1024], "increasing"),
        (("latency", "network_step_microseconds", "value"), "0.5", "faster"),
        (("schema_version",), 2, "schema_version"),
    ),
)
def test_a_changed_input_is_refused(path, value, message):
    raw = copy.deepcopy(pinned())
    set_path(raw, path, value)

    with pytest.raises(CollectiveError, match=message):
        parse_config(raw)


def test_an_unused_source_and_a_duplicate_key_are_refused(tmp_path):
    raw = copy.deepcopy(pinned())
    raw["sources"]["spare"] = dict(raw["sources"]["a100-product"])
    with pytest.raises(CollectiveError, match="no input cites"):
        parse_config(raw)

    path = tmp_path / "config.json"
    text = PINNED.read_text(encoding="utf-8")
    path.write_text(
        text.replace('"element_bytes": 4,', '"element_bytes": 4, "element_bytes": 4,')
    )
    with pytest.raises(CollectiveError, match="duplicate"):
        load_config(path)
    with pytest.raises(CollectiveError, match="config"):
        load_config(tmp_path / "missing.json")
