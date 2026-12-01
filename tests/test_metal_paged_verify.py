import copy
import functools

import pytest

# The report records whether torch was imported before its warning capture.
# Import it here, so the answer is the same on macOS and on the Linux CI job.
import torch  # noqa: F401

from ai_journey.memory_access_report import seal_report
from ai_journey.metal_paged_plan import plan_sha256
from ai_journey.metal_paged_report import GPU_ONLY, MEASUREMENT_BOUNDARY
from ai_journey.metal_paged_verify import MetalPagedVerificationError, verify_report
from test_metal_paged_report import (
    recorded_ceiling,
    small_config,
    synthetic_report,
)


@functools.cache
def _base(directory):
    return synthetic_report(directory)


@pytest.fixture
def report(tmp_path_factory):
    return copy.deepcopy(_base(tmp_path_factory.getbasetemp()))


def resealed(report):
    report = copy.deepcopy(report)
    report.pop("report_sha256")
    return seal_report(report)


def edit(report, path, value):
    target = report
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value(target[path[-1]]) if callable(value) else value
    return report


def test_a_synthetic_report_verifies_with_its_config_and_ceiling(report, tmp_path):
    summary = verify_report(
        report, config=small_config(), ceiling=recorded_ceiling(tmp_path)
    )

    assert summary["measured"] is False
    assert summary["plan_sha256"] == plan_sha256()
    assert summary["correctness_cases"] == 2
    assert summary["identical_repeats"] == dict.fromkeys(
        ("p1_b8", "p1_b16", "p1_b32", "c1"), True
    )
    assert summary["sentinel_rows"] > 0


def test_a_change_without_a_new_seal_is_rejected(report):
    report["summary"]["warnings"] = 5

    with pytest.raises(MetalPagedVerificationError, match="digest"):
        verify_report(report)


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("measured",), True, "measurement"),
        (("evidence_boundary",), MEASUREMENT_BOUNDARY, "boundary"),
        (("evidence_boundary", "vllm_executed"), True, "boundary"),
        (("plan", "steps", 2, "predicted"), ["faster"], "declared plan"),
        (("plan", "declared", 0, "status"), "measured", "declared plan"),
        (("correctness", "cases", 0, "q_sha256"), "0" * 64, "seed"),
        (
            ("correctness", "cases", 0, "placements", "8", "tables_sha256"),
            "0" * 64,
            "seed",
        ),
        (("correctness", "cases", 0, "placements", "16", "sentinel_rows"), 0, "seed"),
        (("correctness", "cases", 1, "reference_sha256"), "0" * 64, "seed"),
        (("correctness", "cases", 0, "unscaled_exp_overflows"), False, "seed"),
        (
            ("correctness", "cases", 0, "outputs", "p1_b8", "max_bound_ratio"),
            1.5,
            "bound",
        ),
        (
            ("benchmark", "points", 0, "sides", "c1", "effective_gb_per_second"),
            1.0,
            "recompute",
        ),
        (
            ("benchmark", "points", 1, "sides", "p1_b16", "samples_ns"),
            [1, 2],
            "samples_ns",
        ),
        (("benchmark", "points", 0, "compulsory_bytes_per_call"), 1, "recompute"),
        (("benchmark", "points", 0, "placements", "32", "free_blocks"), 1, "recompute"),
        (
            ("benchmark", "points", 0, "checks", "torch_sdpa", "max_bound_ratio"),
            1.5,
            "bound",
        ),
        (
            ("memory", "mix", "sides", "p1_b16", "construction_bytes", "kv"),
            0,
            "memory mix",
        ),
        (("memory", "mix", "sides", "c1", "allocated_current_bytes"), 1, "memory mix"),
        (("memory", "mix", "sides", "p1_b8", "readings", "polls"), 0, "form"),
        (("memory", "mix", "tokens", "contiguous", "token_share"), 0.5, "memory mix"),
        (("memory", "mix", "lengths", 0), 99, "memory mix"),
        (("memory", "cannot_show"), "nothing", "memory method"),
        (("speedup", "points", 0, "steps", 0, "verdict"), "faster", "speedup"),
        (("speedup", "hypotheses", 0, "held_at"), [0, 1, 2], "speedup"),
        (("ceiling", "gb_per_second"), 999.0, "supplied ceiling"),
        (
            ("shaders", "kernels", 3, "limits", "static_threadgroup_memory_bytes"),
            8192,
            "shader section",
        ),
        (("verification", "gpu_only"), [], "scope"),
        (("summary", "max_bound_ratio", "c1"), 0.0, "summary"),
        (("run", "elapsed_ns"), 1, "budget"),
    ],
)
def test_a_changed_and_resealed_field_is_rejected(report, tmp_path, path, value, match):
    changed = resealed(edit(report, path, value))

    with pytest.raises(MetalPagedVerificationError, match=match):
        verify_report(changed, ceiling=recorded_ceiling(tmp_path))


@pytest.mark.parametrize(
    "path",
    [
        ("correctness", "cases", 0, "outputs", "c1", "identical_repeats"),
        ("benchmark", "points", 0, "sides", "c1", "samples_ns", 0),
        ("benchmark", "points", 0, "check_groups"),
        ("memory", "mix", "sides", "c1", "readings", "polls"),
        ("summary", "warnings"),
        ("config", "seed"),
        ("host_load", "before", 0),
    ],
)
def test_a_value_of_another_json_type_is_rejected(report, path):
    """1 for true, 1.0 for 1 and true for 1 are other JSON values."""

    def other(value):
        if type(value) is bool:
            return int(value)
        if type(value) is int:
            return float(value)
        return int(value) if value == int(value) else True

    changed = resealed(edit(report, path, other))

    with pytest.raises(MetalPagedVerificationError):
        verify_report(changed)


def test_an_output_that_claims_the_rounded_reference_must_rebuild_it(report):
    entry = report["correctness"]["cases"][0]["outputs"]["p1_b16"]
    entry["differing_from_rounded_reference"] = 0

    with pytest.raises(MetalPagedVerificationError, match="rounded reference"):
        verify_report(resealed(report))


def test_the_report_must_come_from_the_supplied_config(report):
    other = small_config(benchmark={"check_groups": 5})

    with pytest.raises(MetalPagedVerificationError, match="supplied config"):
        verify_report(report, config=other)


def test_a_gpu_only_reading_changed_and_resealed_still_verifies(report):
    """The CPU cannot recompute what only the GPU run saw, so it checks form only."""

    entry = report["memory"]["mix"]["sides"]["p1_b8"]["readings"]
    entry["polls"] = 7
    output = report["correctness"]["cases"][0]["outputs"]["p1_b32"]
    output["identical_repeats"] = False
    report["summary"]["identical_repeats"]["p1_b32"] = False
    changed = resealed(report)

    assert verify_report(changed)["identical_repeats"]["p1_b32"] is False
    assert any("identical_repeats" in text for text in GPU_ONLY)
    assert any("allocator reading" in text for text in GPU_ONLY)


def test_only_the_ceiling_report_checks_the_ceiling_identity(report, tmp_path):
    """The ceiling identity and the elapsed time are checked for form only.

    Without the ceiling report, a resealed change to its digest, its load
    averages or the elapsed time of the run still verifies, as ``GPU_ONLY``
    states. With that report, the change fails.
    """

    report["ceiling"]["report_sha256"] = "0" * 64
    report["ceiling"]["load_average_before"] = [9.0, 9.0, 9.0]
    report["run"]["elapsed_ns"] += 1
    changed = resealed(report)

    assert verify_report(changed)["ceiling_report_sha256"] == "0" * 64
    with pytest.raises(MetalPagedVerificationError, match="supplied ceiling"):
        verify_report(changed, ceiling=recorded_ceiling(tmp_path))
    assert any(text.startswith("the elapsed_ns of the run:") for text in GPU_ONLY)
    assert any(text.startswith("the ceiling:") for text in GPU_ONLY)


@pytest.mark.parametrize("value", [None, [], "report", {"kind": "x"}])
def test_a_malformed_report_is_rejected(value):
    with pytest.raises(MetalPagedVerificationError):
        verify_report(value)


def test_the_inputs_of_the_verifier_are_typed(report):
    with pytest.raises(TypeError):
        verify_report(report, config={"seed": 86})
    with pytest.raises(TypeError):
        verify_report(report, ceiling={"gb_per_second": 1.0})
