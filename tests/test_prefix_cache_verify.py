"""Tests of the independent CPU verifier of Day 87 reports, with tamper cases."""

import copy
from pathlib import Path

import pytest

from ai_journey import prefix_cache_lifecycle, prefix_cache_verify
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.prefix_cache_blocks import PrefixCacheError
from ai_journey.prefix_cache_config import load_config, parse_config
from ai_journey.prefix_cache_disagg import read_references
from ai_journey.prefix_cache_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    build_report,
    seal_report,
)
from ai_journey.prefix_cache_verify import (
    PrefixCacheVerificationError,
    load_report,
    verify_report,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-87-prefix-cache.json"
CONFIG = load_config(PATH)
REFERENCES = read_references(CONFIG.disaggregation, PATH.parent)


@pytest.fixture(scope="module")
def sealed():
    return seal_report(build_report(CONFIG, REFERENCES))


def reseal(report):
    return seal_report({k: v for k, v in report.items() if k != DIGEST_FIELD})


def test_the_pinned_report_verifies_alone_and_against_its_files(sealed):
    assert verify_report(sealed) == CONFIG
    assert verify_report(sealed, config=CONFIG, references=REFERENCES) == CONFIG


def test_load_report_needs_canonical_bytes(tmp_path, sealed):
    path = tmp_path / "report.json"
    path.write_bytes(canonical_json_bytes(sealed) + b"\n")
    assert load_report(path)[DIGEST_FIELD] == sealed[DIGEST_FIELD]

    path.write_bytes(canonical_json_bytes(sealed))
    with pytest.raises(PrefixCacheVerificationError, match="canonical"):
        load_report(path)
    with pytest.raises(PrefixCacheError, match="report"):
        load_report(tmp_path / "missing.json")


def tamper_boundary(report):
    report["evidence_boundary"]["vllm_used"] = True


def tamper_statement(report):
    report["evidence_boundary"]["statement"] += " vLLM ran."


def tamper_config_value(report):
    # A valid config: one fewer running request changes the runs.
    report["config"]["cache"]["max_running"] = 7
    report["config_sha256"] = canonical_sha256(report["config"])


def tamper_config_invalid(report):
    report["config"]["cache"]["max_running"] = 0


def tamper_config_digest(report):
    report["config_sha256"] = "0" * 64


def tamper_reference_content(report):
    device = report["references"]["devices"]["content"]["devices"][0]
    device["memory_bandwidth_gb_per_second"]["value"] = "2040"


def tamper_reference_pin(report):
    report["references"]["links"]["sha256"] = "1" * 64


def tamper_rule(report):
    report["rules"]["hit"] = "A prompt hits every cached block."


def tamper_example_table(report):
    report["lifecycle_example"]["steps"][5]["block_table"][3] = 5


def tamper_example_queue(report):
    report["lifecycle_example"]["steps"][3]["free_queue"] = [7, 8, 9, 2, 3, 4]


def tamper_example_rate(report):
    report["lifecycle_example"]["hit_rate"]["decimal"] = "0.400000"


def tamper_workload_cold(report):
    report["cache"]["workloads"][1]["cold_kv_sha256"] = "2" * 64


def tamper_run_hits(report):
    report["cache"]["runs"][0]["hit_tokens"] += 16


def tamper_run_float(report):
    run = report["cache"]["runs"][1]
    run["hit_tokens"] = float(run["hit_tokens"])


def tamper_run_bool(report):
    report["cache"]["runs"][2]["kv_matches_cold_run"] = 1


def tamper_run_peak(report):
    report["cache"]["runs"][3]["peak_used_blocks"] -= 1


def tamper_run_digest(report):
    report["cache"]["runs"][4]["kv_content_sha256"] = "3" * 64


def tamper_cell_time(report):
    report["disaggregation"]["cells"][0]["prefill_ms"]["decimal"] = "1.000000"


def tamper_cell_verdict(report):
    report["disaggregation"]["cells"][2]["links"][0]["verdict"] = "disaggregate"


def tamper_cell_bool(report):
    report["disaggregation"]["cells"][0]["links"][1]["moving_costs_less"] = 1


def tamper_cell_null(report):
    link = report["disaggregation"]["cells"][2]["links"][0]
    link["break_even_gb_per_second"] = {
        "numerator": 1,
        "denominator": 1,
        "decimal": "1.000000",
    }


def tamper_measured(report):
    report["disaggregation"]["measured"] = True


def tamper_input(report):
    report["disaggregation"]["inputs"]["pairs"][1]["peak_tflops"]["numerator"] *= 2


def tamper_summary(report):
    report["summary"]["runs_matching_cold_kv"] -= 1


def repin_plan(report):
    plan = report["references"]["model_plan"]["content"]
    pin = canonical_sha256(plan)
    report["references"]["model_plan"]["sha256"] = pin
    report["config"]["disaggregation"]["references"]["model_plan"]["sha256"] = pin
    report["config_sha256"] = canonical_sha256(report["config"])


def tamper_plan_loader(report):
    # The model never reads request_lengths, so every recomputed section still
    # matches. Only the Day 61 loader refuses the plan when the lab rebuilds.
    report["references"]["model_plan"]["content"]["request_lengths"] = "16 requests"
    repin_plan(report)


def tamper_kv_budget(report):
    # The verifier's own model has no KV budget check, so these sections match
    # it. 64 streams overflow the Day 61 budget, so the lab refuses to rebuild.
    report["config"]["disaggregation"]["decode_streams"] = 64
    report["config_sha256"] = canonical_sha256(report["config"])
    report["disaggregation"] = prefix_cache_verify._expected_disaggregation(
        report["config"], report["references"]
    )
    report["summary"] = prefix_cache_verify._expected_summary(
        report["lifecycle_example"], report["cache"], report["disaggregation"]
    )


@pytest.mark.parametrize(
    ("tamper", "message"),
    (
        (tamper_boundary, r"evidence_boundary\.vllm_used"),
        (tamper_statement, r"evidence_boundary\.statement"),
        (tamper_config_value, r"cache\.runs\[0\]\."),
        (tamper_config_invalid, "embedded config is invalid"),
        (tamper_config_digest, "config_sha256"),
        (tamper_reference_content, r"references\.devices content"),
        (tamper_reference_pin, r"references\.links is not the file and digest"),
        (tamper_rule, r"rules\.hit"),
        (tamper_example_table, r"lifecycle_example\.steps\[5\]\.block_table\[3\]"),
        (tamper_example_queue, r"lifecycle_example\.steps\[3\]\.free_queue"),
        (tamper_example_rate, r"lifecycle_example\.hit_rate\.decimal"),
        (tamper_workload_cold, r"cache\.workloads\[1\]\.cold_kv_sha256"),
        (tamper_run_hits, r"cache\.runs\[0\]\.hit_tokens"),
        (tamper_run_float, r"cache\.runs\[1\]\.hit_tokens"),
        (tamper_run_bool, r"cache\.runs\[2\]\.kv_matches_cold_run"),
        (tamper_run_peak, r"cache\.runs\[3\]\.peak_used_blocks"),
        (tamper_run_digest, r"cache\.runs\[4\]\.kv_content_sha256"),
        (tamper_cell_time, r"disaggregation\.cells\[0\]\.prefill_ms\.decimal"),
        (tamper_cell_verdict, r"disaggregation\.cells\[2\]\.links\[0\]\.verdict"),
        (tamper_cell_bool, r"cells\[0\]\.links\[1\]\.moving_costs_less"),
        (tamper_cell_null, r"cells\[2\]\.links\[0\]\.break_even_gb_per_second"),
        (tamper_measured, r"disaggregation\.measured"),
        (tamper_input, r"disaggregation\.inputs\.pairs\[1\]\.peak_tflops"),
        (tamper_summary, r"summary\.runs_matching_cold_kv"),
        (tamper_plan_loader, "do not rebuild.*request_lengths"),
        (tamper_kv_budget, "do not rebuild.*Day 61 budget"),
    ),
)
def test_a_resealed_tampered_report_fails_verification(sealed, tamper, message):
    report = copy.deepcopy(sealed)
    tamper(report)

    with pytest.raises(PrefixCacheVerificationError, match=message):
        verify_report(reseal(report))


def test_an_unresealed_change_breaks_the_seal(sealed):
    report = copy.deepcopy(sealed)
    tamper_run_hits(report)

    with pytest.raises(PrefixCacheVerificationError, match="digest"):
        verify_report(report)


def test_a_report_from_another_config_or_other_files_is_refused(sealed):
    other = copy.deepcopy(sealed["config"])
    other["name"] = "another-lab"
    with pytest.raises(PrefixCacheVerificationError, match="not built from this"):
        verify_report(sealed, config=parse_config(other))

    files = copy.deepcopy(REFERENCES)
    files["links"]["content"]["latency"]["nvlink_step_microseconds"]["value"] = "0.7"
    with pytest.raises(PrefixCacheVerificationError, match=r"references\.links"):
        verify_report(sealed, references=files)


def test_a_report_that_differs_only_from_a_rebuild_is_refused(sealed, monkeypatch):
    # The last check compares the report with a fresh build of its config.
    monkeypatch.setattr(
        prefix_cache_verify, "build_report", lambda config, refs: {"kind": "other"}
    )

    with pytest.raises(PrefixCacheVerificationError, match="fresh build"):
        verify_report(copy.deepcopy(sealed))


def test_the_verifier_catches_a_release_order_bug_that_keeps_kv_correct(monkeypatch):
    # Release in forward order: every run still reads cold-run KV, so the
    # build passes its own check, but the free queue and evictions change.
    monkeypatch.setattr(
        prefix_cache_lifecycle, "reversed", lambda items: iter(items), raising=False
    )
    broken = seal_report(build_report(CONFIG, REFERENCES))
    monkeypatch.undo()

    assert broken["summary"]["runs_matching_cold_kv"] == 18
    with pytest.raises(PrefixCacheVerificationError, match=r"lifecycle_example\.steps"):
        verify_report(broken)


def test_the_verifier_refuses_bad_inputs(sealed):
    with pytest.raises(PrefixCacheVerificationError, match="schema"):
        verify_report({"kind": "prefix_cache_disaggregation_model"})
    with pytest.raises(PrefixCacheVerificationError, match="schema"):
        verify_report([sealed])
    with pytest.raises(TypeError):
        verify_report(sealed, config=CONFIG.to_mapping())
    report = copy.deepcopy(sealed)
    report["kind"] = "collective_allreduce_model"
    with pytest.raises(PrefixCacheVerificationError, match="kind"):
        verify_report(reseal(report))
    assert dict(EVIDENCE_BOUNDARY) == sealed["evidence_boundary"]
