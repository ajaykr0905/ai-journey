"""Tests of the sealed report of the load shedding lab."""

from fractions import Fraction
from functools import cache
from pathlib import Path

from ai_journey.memory_access_report import report_digest
from ai_journey.shed_config import load_config
from ai_journey.shed_phases import GOODPUT_RULE, PHASE_RULE
from ai_journey.shed_replicas import POLICY_RULES
from ai_journey.shed_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    build_report,
    policy_specs,
    sealed_report,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/shed.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "e7b356dc4dc23c84f8881daad7e0e7ea430ae84ff72d5392933cd036dc4517bf"


@cache
def report():
    return sealed_report(CONFIG, SOURCE)


def rows():
    return {row["load"]: row for row in report()["rows"]}


def block(load, policy, limit=None):
    (found,) = [
        item
        for item in rows()[load]["policies"]
        if item["policy"] == policy and item["limit"] == limit
    ]
    return found


def p99(item):
    return item["percentiles"][-1]["sojourn_ns"]


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND
    assert found["report_sha256"] == PINNED_SHA256 == report_digest(found)
    assert found["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert found["evidence_boundary"]["new_measurement"] is False
    assert found["evidence_boundary"]["admission_model"] is True
    assert found["rules"]["policies"] == POLICY_RULES
    assert found["rules"]["goodput"] == GOODPUT_RULE
    assert found["rules"]["phase"] == PHASE_RULE
    assert build_report(CONFIG, SOURCE) == {
        key: value for key, value in found.items() if key != "report_sha256"
    }


def test_the_rows_cover_each_load_and_each_policy_in_order():
    assert list(rows()) == list(CONFIG.loads)
    assert policy_specs(CONFIG) == (
        ("admit-all", None),
        ("bounded-queue", 2),
        ("bounded-queue", 4),
        ("bounded-queue", 8),
        ("global-limit", 8),
        ("global-limit", 16),
        ("wait-limit", 5_000_000),
    )
    for row in report()["rows"]:
        assert [(item["policy"], item["limit"]) for item in row["policies"]] == list(
            policy_specs(CONFIG)
        )
        for item in row["policies"]:
            assert item["admitted"] + item["rejected"] == CONFIG.requests
            assert [phase["phase"] for phase in item["phases"]] == ["early", "late"]


def test_admit_all_collapses_above_a_load_of_one():
    below, above = block("0.9", "admit-all"), block("1.3", "admit-all")

    assert below["reject_rate"] == above["reject_rate"] == "0.0000"
    assert p99(below) < 2 * CONFIG.slo_ns < 20 * CONFIG.slo_ns < p99(above)
    # The late half waits longer than the early half: the queue grows.
    early, late = above["phases"]
    assert p99(late) > 1.8 * p99(early)
    assert Fraction(above["goodput_per_s"]) < Fraction(below["goodput_per_s"]) / 10


def test_a_bound_keeps_the_p99_of_the_admitted_requests_finite():
    longest = report()["service"]["sample_max_ns"]
    average = Fraction(report()["service"]["sample_mean_ns"])
    for row in report()["rows"]:
        for item in row["policies"]:
            if item["policy"] == "bounded-queue":
                assert item["max_sojourn_ns"] <= item["limit"] * longest
            if item["policy"] == "wait-limit":
                assert item["max_sojourn_ns"] <= CONFIG.slo_ns - average + longest
    tails = [p99(block(load, "bounded-queue", 4)) for load in CONFIG.loads]
    assert max(tails) < 1.1 * CONFIG.slo_ns


def test_shedding_keeps_the_goodput_above_a_load_of_one():
    for load in ("1.1", "1.2", "1.3"):
        collapsed = Fraction(block(load, "admit-all")["goodput_per_s"])
        for policy, limit in (("bounded-queue", 4), ("wait-limit", CONFIG.slo_ns)):
            kept = block(load, policy, limit)
            assert Fraction(kept["goodput_per_s"]) > 6 * collapsed
            assert Fraction(kept["reject_rate"]) > 0


def test_the_reject_rate_grows_with_the_load():
    for policy, limit in policy_specs(CONFIG)[1:]:
        rates = [
            Fraction(block(load, policy, limit)["reject_rate"]) for load in CONFIG.loads
        ]
        assert rates == sorted(rates), (policy, limit)


def test_the_summary_gives_three_lines_per_load_and_the_seal_last():
    from ai_journey.shed_report import policy_label, summary_lines

    lines = summary_lines(report())

    assert len(lines) == 3 * len(CONFIG.loads) + 1
    assert lines[0].startswith("load=0.7 reject_rate admit-all=0.0000 ")
    assert lines[1].startswith("load=0.7 goodput_per_s admit-all=")
    assert lines[2].startswith("load=0.7 p99_sojourn_ns admit-all=")
    assert "bounded-queue:2=" in lines[0] and "wait-limit:5000000=" in lines[0]
    assert f"admit-all={p99(block('1.3', 'admit-all'))}" in lines[-2]
    assert lines[-1] == (
        f"shed={PINNED_SHA256} rows=7 requests=2000 replicas=4 policies=7 "
        "new_measurement=false"
    )
    assert policy_label({"policy": "global-limit", "limit": 8}) == "global-limit:8"
