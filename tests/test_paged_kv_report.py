"""Tests of the sealed Day 86 report: determinism, sections and the seal."""

from pathlib import Path

import pytest

from ai_journey import paged_kv_report
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.paged_kv_blocks import PagedKVError
from ai_journey.paged_kv_config import load_config, parse_config
from ai_journey.paged_kv_examples import EXAMPLES, run_example
from ai_journey.paged_kv_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    REPORT_KIND,
    build_report,
    report_digest,
    rule_mapping,
    seal_report,
)
from ai_journey.paged_kv_waste import derivation, figure_3, waste_table
from ai_journey.paged_kv_workload import length_sets

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-86-paged-kv.json")


def drawing(requests):
    """Return the pinned config with another number of synthetic draws."""

    raw = CONFIG.to_mapping()
    raw["synthetic"]["requests"] = requests
    return parse_config(raw)


@pytest.fixture(scope="module")
def report():
    return build_report(CONFIG)


def test_two_builds_give_the_same_bytes_and_the_seal_recomputes(report):
    sealed = seal_report(report)

    assert canonical_json_bytes(seal_report(build_report(CONFIG))) == (
        canonical_json_bytes(sealed)
    )
    assert sealed[DIGEST_FIELD] == report_digest(sealed) == canonical_sha256(report)
    with pytest.raises(PagedKVError, match="already sealed"):
        seal_report(sealed)
    with pytest.raises(TypeError):
        seal_report([report])
    with pytest.raises(TypeError):
        build_report(CONFIG.to_mapping())


def test_the_report_has_a_fixed_set_of_sections_and_no_host_data(report):
    assert list(report) == [
        "schema_version",
        "kind",
        "config",
        "config_sha256",
        "rules",
        "examples",
        "simulation",
        "derivation",
        "length_sets",
        "waste",
        "figure_3",
        "summary",
        "evidence_boundary",
    ]
    assert report["kind"] == REPORT_KIND
    assert report["config"] == CONFIG.to_mapping()
    assert report["config_sha256"] == canonical_sha256(CONFIG.to_mapping())
    assert report["rules"] == rule_mapping()
    text = canonical_json_bytes(report).decode("ascii")
    for word in ("hostname", "load_average", "perf_counter", "seconds", "uname"):
        assert word not in text


def test_the_evidence_boundary_claims_no_vllm_gpu_or_timing(report):
    boundary = report["evidence_boundary"]

    assert boundary == dict(EVIDENCE_BOUNDARY)
    assert boundary["simulated_on_cpu"] and boundary["model_only"]
    for claim in (
        "vllm_run",
        "paged_attention_kernel_run",
        "cuda_used",
        "nvidia_gpu_used",
        "attention_computed",
        "timed",
    ):
        assert boundary[claim] is False
    assert "nothing was timed" in boundary["statement"]


def test_the_sections_equal_the_functions_that_build_them(report):
    assert report["derivation"] == derivation(CONFIG)
    assert report["waste"] == waste_table(CONFIG)
    assert report["figure_3"] == figure_3()
    for item, mapping in zip(EXAMPLES, report["examples"]):
        _, steps = run_example(item)
        assert mapping["name"] == item.name and mapping["steps"] == steps
    figure_9 = report["examples"][3]
    assert figure_9["final"]["sharing"] == {"used_blocks": 9, "unshared_blocks": 20}
    assert figure_9["final"]["refcounts"][:3] == [
        {"block": 0, "refcount": 4},
        {"block": 1, "refcount": 4},
        {"block": 3, "refcount": 4},
    ]


def test_the_runs_preempt_and_read_every_sequence_back(report):
    simulation = report["simulation"]
    runs = {(run["set"], run["mode"]): run for run in simulation["runs"]}

    assert (simulation["block_size"], simulation["gpu_blocks"]) == (16, 983)
    assert simulation["cpu_blocks"] == 983
    for (key, mode), run in runs.items():
        summary = run["summary"]
        assert summary["verified_sequences"] == summary["sequences"] == run["requests"]
        assert summary["peak_gpu_blocks"] == 983
        assert summary["peak_cpu_blocks"] <= 983
        assert summary["swap_outs"] + summary["recomputes"] > 0
    # One sample per request: both modes free and take blocks at the same steps.
    for key in ("sharegpt-synthetic", "alpaca-synthetic"):
        swap, recompute = runs[(key, "swap")], runs[(key, "recompute")]
        for field in ("steps", "appended_tokens", "filled_slot_steps", "allocations"):
            assert swap["summary"][field] == recompute["summary"][field]
        assert swap["summary"]["swap_outs"] == recompute["summary"]["recomputes"]
        assert recompute["summary"]["peak_cpu_blocks"] == 0


def test_a_config_that_draws_fewer_requests_than_a_run_gives_no_report():
    # The runs record 96 and 512 requests. With 64 draws, a report would name
    # requests that never ran, so the build must stop.
    with pytest.raises(PagedKVError, match="needs 96"):
        build_report(drawing(64))
    sets = {item.key: item for item in length_sets(drawing(511))}
    with pytest.raises(PagedKVError, match="needs 512"):
        paged_kv_report.run_shapes(sets["alpaca-synthetic"], 512)
    shapes = paged_kv_report.run_shapes(sets["sharegpt-synthetic"], 96)
    assert shapes == sets["sharegpt-synthetic"].shapes[:96]


def test_the_summary_counts_the_sections(report):
    summary = report["summary"]

    assert summary["examples"] == 6
    assert summary["example_steps"] == sum(len(item.operations) for item in EXAMPLES)
    assert (summary["kv_bytes_per_token"], summary["kv_slots"]) == (819_200, 15_728)
    assert summary["batches"]["sharegpt-mean"] == {
        "contiguous-2048": 7,
        "paged-8": 31,
        "paged-16": 30,
        "paged-32": 30,
    }
    assert summary["simulated_runs"] == 4
    assert summary["simulated_requests"] == summary["verified_sequences"] == 1216
    assert summary["preemptions"] == sum(
        run["summary"]["swap_outs"] + run["summary"]["recomputes"]
        for run in report["simulation"]["runs"]
    )
