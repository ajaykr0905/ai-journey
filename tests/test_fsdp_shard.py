"""Tests of the exact FSDP sharding simulator, without torch.

The literal infos below are what torch 2.15.0 FSDP1 recorded on CPU with
gloo on the lab host for the declared toy model at world size 3.
"""

from pathlib import Path

import pytest

from ai_journey.fsdp_config import load_config
from ai_journey.fsdp_planning import partition_parameter_groups
from ai_journey.fsdp_shard import (
    FsdpShardError,
    TensorSpec,
    case_summary,
    case_units,
    expected_rank_record,
    flat_rank_record,
    flat_segments,
    per_parameter_rank_record,
    sharding_section,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"


@pytest.fixture(scope="module")
def sharding():
    return load_config(CONFIG).sharding


def values(first, count):
    return [(first + index + 1) / 256 for index in range(count)]


def record(sharding, key, world, rank):
    return expected_rank_record(sharding, sharding.case(key), world, rank)["units"]


def test_one_flat_unit_at_world_size_three_pads_the_last_rank(sharding):
    ranks = [record(sharding, "fsdp1-full-shard", 3, rank)[0] for rank in range(3)]
    assert [unit["sharded_numel"] for unit in ranks] == [18, 18, 18]
    assert [unit["shard_numel_padded"] for unit in ranks] == [0, 0, 2]
    assert ranks[0]["infos"] == [
        [True, 0, 15, 0, 14],
        [True, 15, 3, 0, 2],
        [False, None, None, None, None],
        [False, None, None, None, None],
        [False, None, None, None, None],
        [False, None, None, None, None],
    ]
    assert ranks[1]["infos"][2:5] == [
        [True, 0, 3, 0, 2],
        [True, 3, 3, 0, 2],
        [True, 6, 12, 0, 11],
    ]
    assert ranks[2]["infos"][4:] == [[True, 0, 9, 12, 20], [True, 9, 7, 0, 6]]
    assert ranks[2]["values"] == values(36, 16) + [0.0, 0.0]
    joined = [value for unit in ranks for value in unit["values"]]
    assert joined[:52] == values(0, 52)


def test_per_layer_units_shard_each_unit_on_its_own(sharding):
    rank1 = record(sharding, "fsdp1-per-layer", 3, 1)
    assert [unit["unit"] for unit in rank1] == ["0", "1", "2"]
    assert [unit["fqns"] for unit in rank1] == [["weight", "bias"]] * 3
    assert rank1[1]["infos"] == [[True, 0, 1, 2, 2], [True, 1, 1, 0, 0]]
    assert rank1[1]["values"] == values(20, 2)
    rank2 = record(sharding, "fsdp1-per-layer", 3, 2)
    assert rank2[2]["infos"] == [[True, 0, 1, 20, 20], [True, 1, 7, 0, 6]]
    assert rank2[2]["shard_numel_padded"] == 2


def test_aligned_units_pad_before_each_parameter_with_42(sharding):
    unit = record(sharding, "fsdp1-aligned", 3, 0)[0]
    assert unit["numels_with_padding"] == [15, 1, 3, 1, 3, 1, 3, 1, 21, 3, 7, 1]
    assert unit["is_padding_mask"] == [False, True] * 6
    assert unit["unpadded_numel"] == 60 and unit["shard_numel_padded"] == 0
    assert unit["values"] == values(0, 15) + [42.0] + values(15, 3) + [42.0]
    last = record(sharding, "fsdp1-aligned", 3, 2)[0]
    assert last["values"][9:12] == [42.0, 42.0, 42.0]
    assert last["values"][-1] == 42.0
    assert last["infos"][4:] == [[True, 0, 9, 12, 20], [True, 12, 7, 0, 6]]


def test_no_shard_keeps_the_whole_flat_parameter_on_every_rank(sharding):
    for rank in range(4):
        unit = record(sharding, "fsdp1-no-shard", 4, rank)[0]
        assert unit["sharded_numel"] == unit["unpadded_numel"] == 52
        assert unit["shard_numel_padded"] == 0
        assert unit["values"] == values(0, 52)
        assert [info[1] for info in unit["infos"]] == [0, 15, 18, 21, 24, 45]


def test_fsdp2_splits_each_parameter_on_dimension_zero(sharding):
    units = record(sharding, "fsdp2-per-parameter", 3, 2)
    weight = units[2]["parameters"][0]
    assert weight["shape"] == [7, 3]
    assert weight["sharded_shape"] == [1, 3]
    assert weight["padded_shape"] == [3, 3]
    assert weight["values"] == values(24 + 6 * 3, 3) + [0.0] * 6
    empty = record(sharding, "fsdp2-per-parameter", 4, 3)[0]["parameters"][1]
    assert empty["sharded_shape"] == [0] and empty["padded_shape"] == [1]
    assert empty["values"] == [0.0]


@pytest.mark.parametrize(
    ("numel", "world", "held"),
    [(6, 4, [2, 2, 2, 0]), (5, 4, [2, 2, 1, 0]), (3, 4, [1, 1, 1, 0]), (8, 4, [2] * 4)],
)
def test_the_split_follows_torch_chunk(sharding, numel, world, held):
    spec = (TensorSpec("w", (numel,), 0),)
    for rank, real in enumerate(held):
        unit = flat_rank_record(
            "",
            spec,
            world_size=world,
            rank=rank,
            sharded=True,
            align_numel=0,
            sharding=sharding,
        )
        chunk = -(-numel // world)
        assert unit["sharded_numel"] == chunk
        assert unit["shard_numel_padded"] == chunk - real
        assert unit["values"][real:] == [0.0] * (chunk - real)


def test_day_56_partition_is_a_byte_budget_not_the_torch_layout(sharding):
    budget = partition_parameter_groups({"model": 52}, world_size=3)
    assert [shard.payload_bytes for shard in budget] == [18, 17, 17]
    summary = case_summary(sharding, sharding.case("fsdp1-full-shard"), 3)
    assert summary["units"][0]["parameter_elements_per_rank"] == [18, 18, 16]


def test_padding_and_copies_over_every_case(sharding):
    section = sharding_section(sharding)
    padding = {
        (item["case"], item["world_size"]): item["padding"] for item in section["cases"]
    }
    assert len(padding) == 6 * 3
    assert padding[("fsdp1-full-shard", 3)] == 2
    assert padding[("fsdp1-per-layer", 4)] == 4
    assert {padding[("fsdp1-aligned", world)] for world in (2, 3, 4)} == {8}
    assert [padding[("fsdp2-per-parameter", world)] for world in (2, 3, 4)] == [
        12,
        8,
        12,
    ]
    no_shard = case_summary(sharding, sharding.case("fsdp1-no-shard"), 3)
    assert no_shard["units"][0]["copies"] == 3 and no_shard["padding"] == 0


def test_units_keep_the_names_that_fsdp1_records(sharding):
    root = case_units(sharding, sharding.case("fsdp1-full-shard"))
    assert [spec.name for spec in root[0][1]] == [
        "0.weight",
        "0.bias",
        "1.weight",
        "1.bias",
        "2.weight",
        "2.bias",
    ]
    layers = case_units(sharding, sharding.case("fsdp1-per-layer"))
    assert [(name, [spec.offset for spec in specs]) for name, specs in layers] == [
        ("0", [0, 15]),
        ("1", [18, 21]),
        ("2", [24, 45]),
    ]


def test_invalid_layouts_are_refused(sharding):
    spec = (TensorSpec("w", (4,), 0),)
    with pytest.raises(FsdpShardError):
        flat_segments((), world_size=2, align_numel=0)
    with pytest.raises(FsdpShardError):
        flat_segments(spec, world_size=0, align_numel=0)
    with pytest.raises(FsdpShardError):
        flat_segments(spec, world_size=2, align_numel=-1)
    with pytest.raises(FsdpShardError):
        per_parameter_rank_record("", spec, world_size=2, rank=2, sharding=sharding)
    with pytest.raises(TypeError):
        case_units(object(), sharding.cases[0])
