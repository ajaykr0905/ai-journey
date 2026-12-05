import dataclasses
import json
import time

import pytest

# The report records whether torch was imported before its warning capture.
# Import it here, so the answer is the same on macOS and on the Linux CI job.
import torch  # noqa: F401

from ai_journey.kernel_metal_geometry import PipelineLimits
from ai_journey.kernel_metal_report import host_environment
from ai_journey.memory_access_report import DIGEST_FIELD
from ai_journey.metal_fused_ceiling import load_ceiling
from ai_journey.metal_paged_config import config_from_mapping
from ai_journey.metal_paged_plan import PLAN, SIDES, plan_sha256
from ai_journey.metal_paged_report import (
    GPU_ONLY,
    MEASUREMENT_BOUNDARY,
    SYNTHETIC_BOUNDARY,
    build_report,
    measure_report,
)
from ai_journey.metal_paged_runtime import MetalPagedRuntime
from ai_journey.metal_paged_source import MetalPagedError
from ai_journey.metal_paged_verify import verify_report
from test_gpu_ceiling_recorded import RECORDED
from test_kernel_metal_runtime import requires_metal
from test_metal_fused_ceiling import write_recorded
from test_metal_liger_emulator import ticking_clock
from test_metal_paged_emulator import PagedEmulator
from test_metal_paged_runtime import paged_runtime

SMALL_CONFIG = {
    "schema_version": 1,
    "name": "metal-paged-small",
    "seed": 86,
    "plan_sha256": plan_sha256(),
    "correctness": {
        "cases": [
            {
                "lengths": [1, 7, 33, 1000],
                "head_dim": 64,
                "inputs": "wide_scores",
                "free_blocks": 2,
            },
            {"lengths": [5, 40], "head_dim": 128, "inputs": "normal", "free_blocks": 0},
        ],
        "repeats": 2,
    },
    "benchmark": {
        "inputs": "normal",
        "shapes": [
            {"batch": 1, "context": 64, "head_dim": 64},
            {"batch": 8, "context": 32, "head_dim": 128},
        ],
        "check_groups": 4,
        "warmup": 1,
        "repeats": 5,
        "target_bytes_per_sample": 1 << 20,
        "max_runtime_seconds": 60,
    },
    "memory": {"sequences": 4, "max_length": 100, "head_dim": 64, "inputs": "normal"},
    "comparison": {"min_faster_ratio": 1.1},
}


def small_config(**changes):
    payload = json.loads(json.dumps(SMALL_CONFIG))
    for section, values in changes.items():
        payload[section].update(values)
    return config_from_mapping(payload)


def recorded_ceiling(directory):
    return load_ceiling(write_recorded(directory))


def synthetic_report(directory, *, config=None, backend=None, clock=None):
    return measure_report(
        config or small_config(),
        recorded_ceiling(directory),
        backend=backend or PagedEmulator(),
        clock=clock or ticking_clock(),
        load_average=lambda: (1.0, 2.0, 3.0),
    )


def test_a_stand_in_backend_makes_a_sealed_synthetic_report(tmp_path):
    report = synthetic_report(tmp_path)

    assert report["measured"] is False
    assert report["backend"] == "injected"
    assert report["evidence_boundary"] == SYNTHETIC_BOUNDARY
    assert report["evidence_boundary"]["vllm_executed"] is False
    assert len(report[DIGEST_FIELD]) == 64
    assert report["plan"]["sha256"] == plan_sha256()
    assert report["warnings"]["torch_imported_before_capture"] is True
    summary = report["summary"]
    assert (summary["correctness_cases"], summary["benchmark_points"]) == (2, 2)
    assert summary["unscaled_exp_overflow_cases"] == [0]
    assert set(summary["hypotheses"]) == {step.step for step in PLAN}
    assert summary["load_average_before"] == [1.0, 2.0, 3.0]
    assert set(summary["points"][0]["median_us_per_call"]) == set(SIDES)
    assert summary["sentinel_rows"] > 0
    assert any("allocator reading" in text for text in GPU_ONLY)
    assert any(text.startswith("the elapsed_ns of the run:") for text in GPU_ONLY)
    assert any(text.startswith("the ceiling:") for text in GPU_ONLY)


def test_each_step_judges_only_the_points_of_its_batch_sizes(tmp_path):
    gains = synthetic_report(tmp_path)["speedup"]
    steps = {
        row["index"]: [step["step"] for step in row["steps"]] for row in gains["points"]
    }

    assert steps[0] == [
        "p1_b32_over_c1",
        "p1_b16_over_c1",
        "p1_b8_over_p1_b32_at_batch_1",
        "c1_over_torch",
    ]
    assert steps[1] == ["p1_b32_over_c1", "p1_b16_over_c1", "c1_over_torch"]
    at_32 = next(
        record
        for record in gains["hypotheses"]
        if record["step"] == "p1_b8_over_p1_b32_at_batch_32"
    )
    assert (at_32["held_at"], at_32["missed_at"]) == ([], [])


def test_the_ceiling_comes_from_one_verified_report(tmp_path):
    report = synthetic_report(tmp_path)
    summary = RECORDED["summary"]
    rates = report["speedup"]["points"][0]["rates"]["p1_b16"]

    assert (
        report["ceiling"]["gb_per_second"] == summary["bandwidth_ceiling_gb_per_second"]
    )
    assert rates["effective_fraction_of_bandwidth"] == pytest.approx(
        rates["effective_gb_per_second"] / summary["bandwidth_ceiling_gb_per_second"]
    )


def test_the_memory_section_sets_each_side_beside_its_design(tmp_path):
    memory = synthetic_report(tmp_path)["memory"]
    mix = memory["mix"]

    assert len(mix["lengths"]) == 4
    assert set(mix["sides"]) == set(mix["checks"]) == set(SIDES)
    assert mix["sides"]["c1"]["construction_bytes"]["kv"] == (
        2 * 4 * 8 * 4 * max(mix["lengths"]) * 64
    )
    assert all(0 < ratio <= 1 for ratio in mix["kv_over_contiguous"].values())
    assert "pad rows" in memory["cannot_show"]


def test_a_refused_pipeline_stops_the_run_before_any_measurement(tmp_path):
    backend = PagedEmulator(limits={"paged_c1_d64": PipelineLimits(1024, 32, 8192)})

    with pytest.raises(MetalPagedError, match="refused paged_c1_d64"):
        synthetic_report(tmp_path, backend=backend)


def test_a_run_past_its_budget_stops_without_a_report(tmp_path):
    config = small_config(benchmark={"max_runtime_seconds": 1})

    with pytest.raises(ValueError, match="max_runtime_seconds"):
        synthetic_report(tmp_path, config=config, clock=ticking_clock(step=10**8))


def test_a_measured_run_needs_a_measured_ceiling(tmp_path):
    from ai_journey.metal_paged_report import _require_ceiling

    ceiling = recorded_ceiling(tmp_path)
    host = dict(ceiling.environment)
    _require_ceiling(ceiling, True, host)
    synthetic = dataclasses.replace(
        ceiling, measured=False, label="synthetic timing, not a measurement"
    )
    with pytest.raises(MetalPagedError, match="measured ceiling"):
        _require_ceiling(synthetic, True, host)
    with pytest.raises(MetalPagedError, match="another interpreter"):
        _require_ceiling(ceiling, True, {**host, "numpy_version": "2.0.0"})
    with pytest.raises(TypeError):
        build_report(small_config(), None)


@requires_metal
def test_this_gpu_with_an_injected_clock_makes_only_a_synthetic_report(tmp_path):
    report = measure_report(
        small_config(),
        recorded_ceiling(tmp_path),
        backend=MetalPagedRuntime(),
        clock=ticking_clock(),
    )

    assert report["measured"] is False
    assert report["backend"] == "torch.mps.compile_shader"
    assert all(entry["admitted"] for entry in report["shaders"]["admissions"])
    assert max(report["summary"]["max_bound_ratio"].values()) <= 1


@requires_metal
def test_this_gpu_makes_a_measured_report_that_verifies_on_the_cpu(tmp_path):
    """A measured run needs a ceiling of the run's own interpreter and platform.

    The test gives the recorded ceiling the environment that the run itself
    records, so it never reads or compares the version of the host.
    """

    runtime = paged_runtime()
    ceiling = dataclasses.replace(
        recorded_ceiling(tmp_path),
        environment=host_environment(runtime.torch_version),
    )
    report = measure_report(
        small_config(), ceiling, backend=runtime, clock=time.perf_counter_ns
    )

    assert report["measured"] is True
    assert report["evidence_boundary"] == MEASUREMENT_BOUNDARY
    assert report["ceiling"]["environment"] == report["environment"]
    assert verify_report(report, config=small_config(), ceiling=ceiling)["measured"]
