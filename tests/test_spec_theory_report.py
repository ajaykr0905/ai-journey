"""Tests of the sealed Day 88 model report."""

import copy
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import spec_theory_report
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.spec_theory_acceptance import SpecTheoryCheckError
from ai_journey.spec_theory_config import SimulationSpec, SpecTheoryError
from ai_journey.spec_theory_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    build_from_file,
    build_report,
    report_digest,
    rule_mapping,
    seal_report,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-88-spec-theory.json"
CONFIG, REFERENCES, REPORT = build_from_file(PATH)


def test_two_builds_give_the_same_bytes_and_hold_no_host_or_time():
    again = build_report(CONFIG, REFERENCES)
    payload = canonical_json_bytes(REPORT)

    assert canonical_json_bytes(again) == payload
    assert set(REPORT) == {
        "schema_version",
        "kind",
        "config",
        "config_sha256",
        "references",
        "rules",
        "acceptance",
        "paper",
        "simulation",
        "sampling",
        "cost",
        "summary",
        "evidence_boundary",
    }
    for word in (b"/Users/", b"load_average", b"perf_counter", b"hostname"):
        assert word not in payload
    assert REPORT["config_sha256"] == canonical_sha256(REPORT["config"])
    assert REPORT["rules"] == rule_mapping()


def test_the_boundary_says_that_nothing_ran_or_was_timed():
    boundary = REPORT["evidence_boundary"]

    assert boundary == dict(EVIDENCE_BOUNDARY)
    for key in ("vllm_used", "draft_model_run", "gpu_used", "cuda_used", "timed"):
        assert boundary[key] is False
    assert boundary["model_only"] is True
    assert "nothing was timed" in boundary["statement"]
    assert REPORT["cost"]["measured"] is False


def test_the_report_embeds_the_referenced_configs_and_their_pins():
    for role in ("model_plan", "devices"):
        item = REPORT["references"][role]
        assert item == REFERENCES[role]
        assert item["sha256"] == canonical_sha256(item["content"])
        assert item["sha256"] == REPORT["config"]["cost"]["references"][role]["sha256"]


def test_the_summary_counts_the_sections():
    summary = REPORT["summary"]

    assert summary["gain_cells"] == 54
    assert summary["gain_cells_where_speculation_pays"] == 53
    assert summary["largest_best_draft_tokens"] == 13
    assert summary["patterns_enumerated"] == 9 * sum(2**k for k in range(1, 9))
    assert summary["table_4_rows_within_rounding_at_printed_inputs"] == 9
    assert summary["table_4_rows_within_rounding_range"] == 12
    assert summary["simulation_cells"] == 27
    assert summary["simulated_steps"] == 27 * 2000
    assert summary["sampling_cases"] == 8
    assert summary["cost_rows"] == 32
    assert summary["cost_verdicts"]["0.800000"] == {
        "speculate": 22,
        "decode": 4,
        "does-not-fit": 6,
    }


def test_the_seal_covers_every_other_field():
    sealed = seal_report(REPORT)

    assert sealed[DIGEST_FIELD] == report_digest(REPORT)
    assert sealed[DIGEST_FIELD] == canonical_sha256(REPORT)
    with pytest.raises(SpecTheoryError, match="already sealed"):
        seal_report(sealed)
    changed = copy.deepcopy(REPORT)
    changed["summary"]["cost_rows"] = 31
    assert report_digest(changed) != sealed[DIGEST_FIELD]


def test_a_failed_proof_stops_the_build(monkeypatch):
    honest = spec_theory_report.proofs_mapping

    def broken(cases):
        proofs = honest(cases)
        proofs[1]["output_equals_target"] = False
        return proofs

    monkeypatch.setattr(spec_theory_report, "proofs_mapping", broken)
    with pytest.raises(SpecTheoryCheckError, match="draft-misses-a-token"):
        build_report(CONFIG, REFERENCES)


def test_draws_from_a_wrong_draft_stop_the_build(monkeypatch):
    honest = SimulationSpec.draft
    monkeypatch.setattr(
        SimulationSpec,
        "draft",
        lambda spec, alpha: honest(spec, alpha + Fraction(1, 20)),
    )

    with pytest.raises(SpecTheoryCheckError, match="draws at alpha"):
        build_report(CONFIG, REFERENCES)


def test_build_report_refuses_bad_inputs():
    with pytest.raises(TypeError):
        build_report(CONFIG.to_mapping(), REFERENCES)
    with pytest.raises(SpecTheoryError, match="references"):
        build_report(CONFIG, {"devices": REFERENCES["devices"]})
