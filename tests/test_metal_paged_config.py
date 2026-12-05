import dataclasses
import json
from pathlib import Path

import pytest

from ai_journey.metal_paged_config import (
    MAX_POINT_KV_BYTES,
    PagedShape,
    compulsory_bytes,
    config_from_mapping,
    load_config,
)
from ai_journey.metal_paged_plan import (
    BATCHES,
    DECLARED,
    PLAN,
    SIDES,
    PagedStep,
    kernel_digests,
    plan_mapping,
    plan_sha256,
    require_plan,
    side_block,
    side_kernel,
)
from ai_journey.metal_paged_reference import kv_bytes
from ai_journey.metal_paged_source import KERNELS, PROBE_EXP, MetalPagedError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-86-metal-paged.json"


def day86():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def changed(path, value):
    payload = day86()
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return payload


def test_the_plan_compares_five_sides_with_sealed_kernel_digests():
    assert SIDES == ("p1_b8", "p1_b16", "p1_b32", "c1", "torch_sdpa")
    assert [(step.first, step.base, step.batches, step.predicted) for step in PLAN] == [
        ("p1_b32", "c1", (1, 8, 32), ("no_clear_difference",)),
        ("p1_b16", "c1", (1, 8, 32), ("no_clear_difference", "slower")),
        ("p1_b8", "p1_b32", (1,), ("slower",)),
        ("p1_b8", "p1_b32", (32,), ("no_clear_difference",)),
        ("c1", "torch_sdpa", (1, 8, 32), ("slower",)),
    ]
    assert set(kernel_digests()) == set(KERNELS) - {PROBE_EXP}
    assert plan_mapping()["kernels"] == kernel_digests()
    assert [side_block(side) for side in SIDES[:3]] == [8, 16, 32]
    assert side_kernel("p1_b16", 128) == "paged_p1_b16_d128"
    assert side_kernel("c1", 64) == "paged_c1_d64"
    with pytest.raises(MetalPagedError):
        side_kernel("torch_sdpa", 64)
    assert len(plan_sha256()) == 64


def test_each_paper_number_is_a_declared_input_with_its_source():
    assert [entry["value"] for entry in DECLARED] == [
        "20 to 26 percent higher",
        "16 tokens",
        "20.4 to 38.2 percent",
    ]
    for entry in DECLARED:
        assert entry["status"] == "declared"
        assert entry["source"].startswith("W. Kwon and others")
        assert "SOSP 2023" in entry["source"]
    assert plan_mapping()["declared"] == [dict(entry) for entry in DECLARED]
    assert "declares 20 to 26 percent" in PLAN[1].hypothesis


def test_a_step_applies_only_at_its_batch_sizes():
    assert [step.applies(1) for step in PLAN] == [True, True, True, False, True]
    assert [step.applies(8) for step in PLAN] == [True, True, False, False, True]
    assert BATCHES == (1, 8, 32)


def test_a_changed_hypothesis_changes_the_plan_digest():
    other = (dataclasses.replace(PLAN[0], predicted=("faster",)), *PLAN[1:])
    narrower = (dataclasses.replace(PLAN[0], batches=(1,)), *PLAN[1:])

    assert plan_sha256(other) != plan_sha256() != plan_sha256(narrower)


@pytest.mark.parametrize(
    "change",
    [
        {"first": "p1_b64"},
        {"base": "c1", "first": "c1"},
        {"batches": ()},
        {"batches": (2,)},
        {"batches": (1, 1)},
        {"predicted": ()},
        {"predicted": ("faster", "faster")},
        {"hypothesis": ""},
        {"change": "x" * 701},
    ],
)
def test_a_malformed_step_is_refused(change):
    with pytest.raises(MetalPagedError):
        dataclasses.replace(PLAN[0], **change)


def test_a_plan_needs_distinct_steps():
    with pytest.raises(MetalPagedError, match="own name"):
        require_plan((PLAN[0], PLAN[0]))
    with pytest.raises(TypeError):
        require_plan((PLAN[0], "step"))
    assert isinstance(PLAN[0], PagedStep)


def test_the_pinned_config_names_the_plan_and_covers_the_grid():
    config = load_config(CONFIG)
    shapes = config.benchmark.shapes

    assert config.plan_sha256 == plan_sha256()
    assert {shape.batch for shape in shapes} == set(BATCHES)
    assert {shape.head_dim for shape in shapes} == {64, 128}
    assert min(shape.context for shape in shapes) == 512
    assert max(shape.context for shape in shapes) == 8192
    assert config.benchmark.repeats % len(SIDES) == 0
    assert config.comparison.min_faster_ratio == 1.1
    work = config.planned_work()
    assert (work["benchmark_points"], work["sides_per_point"]) == (14, 5)
    assert work["correctness_launches"] == 4 * 4 * 2
    assert config_from_mapping(config.to_mapping()) == config
    assert len(config.fingerprint()) == 64


def test_a_timing_shape_must_fit_four_copies_on_the_device():
    largest = PagedShape(8, 8192, 64)

    assert kv_bytes(largest.layout()) == MAX_POINT_KV_BYTES
    assert compulsory_bytes(largest.layout()) == MAX_POINT_KV_BYTES + 8 * 64 * 64
    with pytest.raises(MetalPagedError, match="four copies"):
        PagedShape(8, 8192, 128)
    with pytest.raises(MetalPagedError, match="multiple of 32"):
        PagedShape(1, 500, 64)
    with pytest.raises(MetalPagedError, match="batch sizes of the plan"):
        PagedShape(2, 512, 64)


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("plan_sha256",), "0" * 64, "declared plan"),
        (("schema_version",), 2, "schema_version"),
        (("name",), "Day 86", "slug"),
        (("correctness", "cases", 0, "lengths"), [7, 9, 33, 100], "1 token"),
        (("correctness", "cases", 0, "lengths"), [1, 9, 33, 100], "2 to 7"),
        (("correctness", "cases", 1, "inputs"), "normal", "wide_scores"),
        (("correctness", "cases", 0, "lengths"), [5, 5], "two or more"),
        (("correctness", "cases", 2, "head_dim"), 96, "head_dim"),
        (("correctness", "repeats"), 1, "repeats"),
        (("benchmark", "repeats"), 12, "multiple of the 5"),
        (("benchmark", "check_groups"), 1, "check_groups"),
        (
            ("benchmark", "shapes", 1),
            {"batch": 1, "context": 512, "head_dim": 64},
            "once",
        ),
        (("benchmark", "shapes", 0, "batch"), True, "batch"),
        (("memory", "sequences"), 1, "sequences"),
        (("memory", "max_length"), 4096, "padded cache"),
        (("comparison", "min_faster_ratio"), 0.5, "min_faster_ratio"),
        (("memory",), {"sequences": 4}, "memory fields"),
    ],
)
def test_a_config_that_breaks_a_rule_is_refused(path, value, match):
    with pytest.raises(MetalPagedError, match=match):
        config_from_mapping(changed(path, value))


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [("free_blocks", 0, "free blocks"), ("head_dim", 64, "both head")],
)
def test_free_blocks_and_both_head_dims_must_appear_in_some_case(field, value, match):
    payload = day86()
    for case in payload["correctness"]["cases"]:
        case[field] = value

    with pytest.raises(MetalPagedError, match=match):
        config_from_mapping(payload)
