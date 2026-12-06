"""Tests of the sealed Day 89 report: determinism, its sections and its seal."""

from pathlib import Path

import pytest

from ai_journey import radix_cache_compare
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.prefix_cache_workload import RequestSpec
from ai_journey.radix_cache_config import load_config, read_workloads
from ai_journey.radix_cache_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    REPORT_KIND,
    build_from_file,
    build_report,
    report_digest,
    rule_mapping,
    seal_report,
)
from ai_journey.radix_cache_runs import make_side, run_requests
from ai_journey.radix_cache_tree import RadixCacheCheckError, RadixCacheError

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-89-radix-cache.json"
CONFIG = load_config(PATH)
REFERENCE = read_workloads(CONFIG, PATH.parent)[0]


@pytest.fixture(scope="module")
def report():
    return build_report(CONFIG, REFERENCE)


def test_two_builds_give_the_same_bytes_and_the_file_build_agrees(report):
    again = build_report(CONFIG, REFERENCE)
    config, from_file = build_from_file(PATH)

    assert canonical_json_bytes(again) == canonical_json_bytes(report)
    assert config == CONFIG and from_file == report
    assert report["kind"] == REPORT_KIND
    assert report["config_sha256"] == canonical_sha256(CONFIG.to_mapping())
    assert report["references"]["workloads"]["sha256"] == CONFIG.workloads.sha256
    assert report["rules"] == rule_mapping()
    assert report["evidence_boundary"] == dict(EVIDENCE_BOUNDARY)


def test_the_report_holds_no_host_path_clock_or_measured_time(report):
    text = canonical_json_bytes(report).decode("ascii")

    assert "/Users/" not in text and "load_1m" not in text
    boundary = report["evidence_boundary"]
    assert boundary["timed"] is False and boundary["sglang_used"] is False
    assert boundary["vllm_used"] is False and boundary["gpu_used"] is False
    assert boundary["times_are_declared_cost_model"] is True


def test_the_sections_hold_every_run_and_every_check(report):
    compare, schedule, summary = (
        report["compare"],
        report["schedule"],
        report["summary"],
    )

    assert compare["sides"] == ["block-16", "block-64", "radix-finish", "radix-prefill"]
    assert len(compare["runs"]) == summary["compare_runs"] == 36
    assert summary["compare_runs_matching_cold_kv"] == 36
    assert len(schedule["runs"]) == summary["schedule_runs"] == 36
    assert summary["schedule_runs_matching_cold_kv"] == 36
    assert summary["theorem_reaches_bound"] == {"fcfs": False, "lspf": True}
    assert summary["cold_wait_steps"] == {"fcfs": [4, 4, 4, 4], "lspf": [8, 16, 32, 64]}
    assert len(report["cases"]) == summary["cases"] == 5
    assert summary["saved_prefill_tokens"]["block-16"] == sum(
        run["hit_tokens"] for run in compare["runs"] if run["cache"] == "block-16"
    )
    assert schedule["costs_microseconds"]["decode_microseconds_per_token"] == {
        "numerator": 500,
        "denominator": 1,
        "decimal": "500.000000",
    }
    pairs = summary["lspf_against_fcfs"]
    for side in schedule["sides"]:
        counts = pairs[side]
        assert counts["more_hits"] + counts["same_hits"] + counts["fewer_hits"] == 9
        # The cost model has no step cost, so only saved prefill raises throughput.
        assert counts["higher_throughput"] == counts["more_hits"]


def test_the_example_section_records_the_tree_after_each_step(report):
    steps = {step["time"]: step for step in report["tree_example"]["steps"]}

    assert steps[7]["splits"] == [["1-6", "11-14"]]
    assert steps[8]["evicted"] == ["21-24"] and steps[8]["tree"] == "1-6@1{11-14}"
    assert steps[10]["evicted"] == ["11-14"] and steps[10]["decode_tokens"] == 2
    assert (steps[13]["hit_tokens"], steps[13]["computed_tokens"]) == (9, 1)
    assert steps[13]["splits"] == [["31-33", "34"]]
    assert steps[15]["duplicate_tokens"] == 1
    assert steps[16]["evicted"] == ["41-50"] and steps[16]["free_tokens"] == 11
    assert report["tree_example"]["hit_rate"]["decimal"] == "0.543478"


def test_a_run_that_reads_other_kv_than_a_cold_run_stops_the_build(monkeypatch):
    monkeypatch.setattr(radix_cache_compare, "cold_kv_sha256", lambda r: "0" * 64)

    with pytest.raises(RadixCacheCheckError, match="broke KV"):
        build_report(CONFIG, REFERENCE)


def test_a_build_needs_the_config_and_its_pinned_reference():
    with pytest.raises(TypeError):
        build_report(CONFIG.to_mapping(), REFERENCE)
    for wrong in (
        {**REFERENCE, "sha256": "1" * 64},
        {**REFERENCE, "file": "day-86-paged-kv.json"},
        {key: REFERENCE[key] for key in ("file", "sha256")},
    ):
        with pytest.raises(RadixCacheError, match="reference"):
            build_report(CONFIG, wrong)
    changed = {**REFERENCE, "content": {**REFERENCE["content"], "name": "other"}}
    with pytest.raises(RadixCacheError, match="changed"):
        build_report(CONFIG, changed)


def test_the_seal_covers_every_other_field(report):
    sealed = seal_report(report)

    assert sealed[DIGEST_FIELD] == report_digest(sealed) == report_digest(report)
    assert set(sealed) == set(report) | {DIGEST_FIELD}
    with pytest.raises(RadixCacheError, match="already sealed"):
        seal_report(sealed)
    with pytest.raises(TypeError):
        seal_report([report])
    changed = {**report, "cases": report["cases"][:4]}
    assert report_digest(changed) != sealed[DIGEST_FIELD]


def test_the_rules_state_the_unit_of_each_count_that_differs_by_side(report):
    # The same 4 duplicate tokens count as 1 block on a block side and as 4
    # tokens on the radix side, so the rules must name each unit.
    requests = (
        RequestSpec("a", (1, 2, 3), (4, 9), None),
        RequestSpec("b", (1, 2, 3, 4, 5), (6,), None),
    )
    found = {}
    for label in ("block-4", "radix-finish"):
        record = run_requests(
            requests, make_side(label, 64), workload="lab", order="fcfs", max_running=2
        )
        found[label] = record.counts["duplicates"]
    assert found == {"block-4": 1, "radix-finish": 4}
    for run in report["compare"]["runs"]:
        if run["cache"].startswith("block-"):
            size = int(run["cache"].split("-")[1])
            assert run["evicted_tokens"] == run["evictions"] * size
            assert run["splits"] == 0
    radix = [run for run in report["compare"]["runs"] if run["evictions"]]
    assert any(run["evicted_tokens"] > run["evictions"] for run in radix)

    counts = " ".join(report["rules"].get("counts", "").split())
    assert "evicted blocks on a block side and evicted nodes on a radix side" in counts
    assert "duplicate full blocks that a block side keeps" in counts
    assert "the duplicate tokens that the radix tree frees" in counts
