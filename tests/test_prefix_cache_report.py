"""Tests of the sealed Day 87 report builder."""

import json
from pathlib import Path

import pytest

from ai_journey import prefix_cache_report
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.prefix_cache_blocks import PrefixCacheError
from ai_journey.prefix_cache_config import load_config
from ai_journey.prefix_cache_disagg import read_references
from ai_journey.prefix_cache_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    PrefixCacheCheckError,
    build_from_file,
    build_report,
    report_digest,
    seal_report,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-87-prefix-cache.json"
CONFIG = load_config(PATH)
REFERENCES = read_references(CONFIG.disaggregation, PATH.parent)


@pytest.fixture(scope="module")
def report():
    return build_report(CONFIG, REFERENCES)


def test_two_builds_give_the_same_bytes_and_the_file_build_agrees(report):
    again = build_from_file(PATH)

    assert again[0] == CONFIG
    assert canonical_json_bytes(again[1]) == canonical_json_bytes(report)
    assert len(canonical_json_bytes(report)) < 1024 * 1024


def test_the_seal_covers_every_other_field(report):
    sealed = seal_report(report)

    assert sealed[DIGEST_FIELD] == report_digest(report) == canonical_sha256(report)
    assert report_digest(sealed) == sealed[DIGEST_FIELD]
    with pytest.raises(PrefixCacheError, match="already sealed"):
        seal_report(sealed)


def test_the_summary_counts_the_checks_and_the_verdicts(report):
    summary = report["summary"]

    assert summary["runs"] == summary["runs_matching_cold_kv"] == 18
    assert (summary["example_steps"], summary["example_steps_from_page"]) == (8, 6)
    assert summary["cells"] == 18
    assert summary["prefill_compute_bound_cells"] == 18
    assert summary["decode_memory_bound_cells"] == 18
    assert summary["verdicts"] == {
        "nvlink": {"disaggregate": 9, "link-bound": 0, "colocate": 9},
        "infiniband": {"disaggregate": 7, "link-bound": 2, "colocate": 9},
    }
    assert summary["saved_prefill_tokens"] == sum(
        run["hit_tokens"] for run in report["cache"]["runs"]
    )
    assert set(summary["best_hit_rate"]) == {
        "shared-system-prompt",
        "multi-turn-chat",
        "few-shot",
    }


def test_the_example_records_the_page_steps_with_their_free_queues(report):
    steps = report["lifecycle_example"]["steps"]

    assert [step["operation"] for step in steps] == [
        "admit",
        "decode",
        "admit",
        "finish",
        "finish",
        "admit",
        "finish",
        "evict",
    ]
    assert steps[2]["hit_blocks"] == [0, 1] and steps[2]["hit_tokens"] == 8
    assert steps[3]["freed"] == [4, 3, 2] and steps[3]["cached_free"] == [3, 2]
    assert steps[5]["block_table"] == [0, 1, 2, 7, 8, 9, 4, 3]
    assert steps[5]["evicted"] == [3] and steps[5]["free_queue"] == [6, 5]
    assert steps[1]["new_blocks"] == [4] and steps[1]["cached"] == [3]
    assert steps[7]["evicted"] == [5, 4] and steps[7]["request"] is None
    assert report["lifecycle_example"]["hit_rate"]["numerator"] == 10


def test_the_report_embeds_the_references_and_holds_no_host_or_time(report):
    for role, name in (
        ("model_plan", "day-61-inference-plan.json"),
        ("devices", "day-82-triton-tc.json"),
        ("links", "day-83-collective-model.json"),
    ):
        content = json.loads((ROOT / "config" / name).read_text(encoding="utf-8"))
        assert report["references"][role]["content"] == content
        assert report["references"][role]["sha256"] == canonical_sha256(content)
    assert report["evidence_boundary"] == dict(EVIDENCE_BOUNDARY)
    assert report["disaggregation"]["model"] is True
    assert report["disaggregation"]["measured"] is False
    text = canonical_json_bytes(report).decode("ascii")
    for word in ("hostname", "load_1m", "elapsed", "/Users/"):
        assert word not in text


def test_a_run_that_reads_other_kv_than_a_cold_run_stops_the_build(monkeypatch):
    monkeypatch.setattr(
        prefix_cache_report, "cold_kv_sha256", lambda requests: "0" * 64
    )

    with pytest.raises(PrefixCacheCheckError, match="cold run would not"):
        prefix_cache_report.cache_mapping(CONFIG)


def test_build_report_refuses_other_inputs():
    with pytest.raises(TypeError):
        build_report(CONFIG.to_mapping(), REFERENCES)
    with pytest.raises(PrefixCacheError):
        build_report(CONFIG, [])
