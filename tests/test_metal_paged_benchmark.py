import time
from types import SimpleNamespace

import numpy
import pytest

from ai_journey.metal_paged_benchmark import (
    TRAFFIC_MODEL,
    benchmark_point,
    modeled_bytes,
    point_placements,
)
from ai_journey.metal_paged_config import PagedPoint, PagedShape, compulsory_bytes
from ai_journey.metal_paged_memory import (
    COUNTERS_CANNOT_SHOW,
    construction_bytes,
    measure_mix,
    mix_layout,
    mix_placements,
    side_memory,
    token_slots,
)
from ai_journey.metal_paged_plan import SIDES
from ai_journey.metal_paged_reference import DecodeLayout, dense_layout
from ai_journey.metal_paged_source import MetalPagedError
from test_kernel_metal_runtime import requires_metal
from test_metal_liger_emulator import ticking_clock
from test_metal_paged_emulator import PagedEmulator, readings
from test_metal_paged_runtime import paged_runtime

POINT = PagedPoint(0, PagedShape(2, 64, 64))
MIX = SimpleNamespace(sequences=6, max_length=90, head_dim=64, inputs="normal")


def timed(backend=None, clock=None, point=POINT):
    return benchmark_point(
        backend or PagedEmulator(),
        seed=86,
        point=point,
        inputs="normal",
        check_groups=4,
        warmup=1,
        repeats=5,
        target_bytes_per_sample=1 << 20,
        clock=clock or ticking_clock(),
    )


def test_a_point_times_five_sides_in_plan_order_with_raw_samples():
    mapping = timed().to_mapping()
    layout = dense_layout(2, 64, 64)
    calls = -(-(1 << 20) // compulsory_bytes(layout))

    assert mapping["side_order"] == list(SIDES)
    assert set(mapping["checks"]) == set(SIDES)
    for side, entry in mapping["sides"].items():
        assert entry["calls_per_sample"] == calls
        assert len(entry["samples_ns"]) == 5
        assert entry["modeled_bytes_per_call"] == modeled_bytes(side, layout)
    assert mapping["compulsory_bytes_per_call"] == 2 * 4 * 8 * 2 * 65 * 64
    assert set(mapping["placements"]) == {"8", "16", "32"}
    assert all(entry["free_blocks"] == 0 for entry in mapping["placements"].values())
    assert mapping["launches"]["c1"]["kernel"] == "paged_c1_d64"


def test_the_traffic_model_adds_the_table_reads_of_every_group():
    layout = dense_layout(2, 64, 128)
    compulsory = compulsory_bytes(layout)

    assert modeled_bytes("p1_b8", layout) == compulsory + 4 * (8 * 16 + 2 * 16)
    assert modeled_bytes("p1_b32", layout) == compulsory + 4 * (8 * 4 + 2 * 16)
    assert modeled_bytes("c1", layout) == compulsory + 8 * 16
    assert modeled_bytes("torch_sdpa", layout) is None
    assert "no model" in TRAFFIC_MODEL["torch_sdpa"]


def test_each_point_draws_its_own_shuffled_placements():
    layout = dense_layout(2, 64, 64)
    one, two = point_placements(86, 0, layout), point_placements(86, 1, layout)

    assert one[8].tables.tolist() != two[8].tables.tolist()
    assert one[32].used == 4


def test_a_side_that_breaks_its_bound_at_a_point_stops_the_run():
    def corrupt(side, output):
        if side == "torch_sdpa":
            output = output.copy()
            output[0] += numpy.float32(0.5)
        return output

    with pytest.raises(MetalPagedError, match="torch_sdpa"):
        timed(PagedEmulator(corrupt=corrupt))


def test_the_bytes_of_each_side_follow_its_construction():
    layout = DecodeLayout((5, 40, 17), 64)
    chosen = mix_placements(86, layout)
    rows = 2 * 4 * 24 * 64

    assert construction_bytes("p1_b8", layout, chosen) == {
        "kv": 2 * 4 * (1 + 5 + 3) * 8 * 8 * 64,
        "index": 4 * (9 + 6),
        "query_output": rows,
    }
    assert construction_bytes("c1", layout, chosen)["kv"] == 2 * 4 * 8 * 3 * 40 * 64
    assert construction_bytes("torch_sdpa", layout, chosen)["index"] == 3 * 40
    slots = token_slots(layout)
    assert slots["tokens"] == 62
    assert slots["contiguous"] == {
        "allocated_tokens": 120,
        "pad_tokens": 58,
        "token_share": 62 / 120,
    }
    assert slots["paged"]["32"]["allocated_tokens"] == 32 * 4
    with pytest.raises(MetalPagedError):
        construction_bytes("n0", layout, chosen)


def test_the_memory_mix_measures_and_checks_each_side():
    def by_side(side):
        sizes = {"p1_b8": 3, "p1_b16": 4, "p1_b32": 5, "c1": 8, "torch_sdpa": 9}
        return readings(current=sizes[side] << 20)

    record = measure_mix(
        PagedEmulator(memory=lambda side: by_side(side)), seed=86, controls=MIX
    )
    layout = mix_layout(86, MIX)

    assert record["lengths"] == list(layout.lengths)
    assert set(record["sides"]) == set(record["checks"]) == set(SIDES)
    assert record["kv_over_contiguous"]["p1_b16"] == (
        record["sides"]["p1_b16"]["construction_bytes"]["kv"]
        / record["sides"]["c1"]["construction_bytes"]["kv"]
    )
    assert record["allocated_over_contiguous"] is None
    assert all(entry["max_bound_ratio"] <= 1 for entry in record["checks"].values())
    assert "pad rows" in COUNTERS_CANNOT_SHOW


def test_malformed_memory_readings_are_refused():
    layout = DecodeLayout((5, 40), 64)
    chosen = mix_placements(86, layout)
    broken = readings()
    broken["polls"] = 0

    with pytest.raises(MetalPagedError, match="poll count"):
        side_memory("c1", layout, chosen, broken)
    broken = readings()
    broken["before"]["current_bytes"] = -1
    with pytest.raises(MetalPagedError, match="two byte counts"):
        side_memory("c1", layout, chosen, broken)


@requires_metal
def test_this_gpu_times_a_small_point_and_measures_a_small_mix():
    runtime = paged_runtime()
    point = PagedPoint(0, PagedShape(1, 512, 128))

    mapping = timed(runtime, time.perf_counter_ns, point).to_mapping()
    assert mapping["sides"]["c1"]["timing"]["median_ns"] > 0
    record = measure_mix(runtime, seed=86, controls=MIX)
    sides = record["sides"]
    for side in SIDES:
        assert sides[side]["allocated_current_bytes"] > 0
        assert sides[side]["readings"]["polls"] >= 1
