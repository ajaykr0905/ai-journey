"""Tests of the sealed report of the retry storms lab."""

from fractions import Fraction
from functools import cache
from pathlib import Path

from ai_journey.memory_access_report import report_digest
from ai_journey.retry_config import load_config
from ai_journey.retry_policies import POLICIES, POLICY_RULES
from ai_journey.retry_pulse import PHASES
from ai_journey.retry_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    build_report,
    sealed_report,
    summary_lines,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/retry.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "f88727f1f479f74dac24adb9cf78e1a21f5e9ac9aac8a5def55d198fcbdfb901"


@cache
def report():
    return sealed_report(CONFIG, SOURCE)


def policies(load):
    (row,) = [row for row in report()["rows"] if row["load"] == load]
    return {item["policy"]: item for item in row["policies"]}


def phase(item, name):
    return item["phases"][PHASES.index(name)]


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND
    assert found["report_sha256"] == PINNED_SHA256
    assert found["report_sha256"] == report_digest(found)
    assert found["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert found["evidence_boundary"]["new_measurement"] is False
    assert found["evidence_boundary"]["retry_model"] is True
    assert found["rules"]["policies"] == POLICY_RULES
    assert build_report(CONFIG, SOURCE) == {
        key: value for key, value in found.items() if key != "report_sha256"
    }


def test_the_rows_cover_each_load_and_each_policy_in_order():
    rows = report()["rows"]

    assert [row["load"] for row in rows] == ["0.22", "0.5", "0.7"]
    for row in rows:
        assert [item["policy"] for item in row["policies"]] == list(POLICIES)
        assert row["requests"] == 3000 + 60 * 4
        assert Fraction(row["pulse_load"]) > 1
        assert row["pulse_start_ns"] < row["pulse_end_ns"]
        for item in row["policies"]:
            assert [block["phase"] for block in item["phases"]] == list(PHASES)
            assert item["attempts"] == sum(b["attempts"] for b in item["phases"])
            assert item["requests"] == row["requests"]
            assert item["wasted_ns"] <= item["busy_ns"]
            assert item["recovered"] == (item["recovery_ns"] is not None)


def test_no_retry_sends_one_attempt_for_each_request():
    for load in CONFIG.loads:
        item = policies(load)["no-retry"]
        assert item["amplification"] == "1.000" and item["retries"] == 0
        assert item["recovered"]


def test_before_the_pulse_no_policy_retries_and_each_request_succeeds():
    for load in CONFIG.loads:
        for item in policies(load).values():
            before = phase(item, "before")
            assert before["retries"] == 0
            assert before["success_rate"] == "1.0000"


def test_immediate_retries_keep_the_fleet_overloaded_after_the_pulse():
    # With k = 3 the retries can make the load 4 * rho. For rho 0.5 and
    # 0.7 that is above 1: every attempt after the pulse times out.
    for load in ("0.5", "0.7"):
        for name in ("immediate", "backoff"):
            after = phase(policies(load)[name], "after")
            assert after["amplification"] == "4.000"
            assert after["successes"] == 0
            assert after["wasted_share"] == "1.0000"
            assert policies(load)[name]["recovery_ns"] is None
    # For rho 0.22, 4 * rho = 0.88 is below 1, and the fleet recovers late.
    found = policies("0.22")
    assert found["immediate"]["recovery_ns"] > 20 * found["no-retry"]["recovery_ns"]


def test_the_budget_recovers_at_each_load():
    for load in CONFIG.loads:
        found = policies(load)
        budget = found["budget"]
        assert budget["recovered"]
        assert Fraction(budget["amplification"]) <= 1 + CONFIG.ratio
        assert budget["retries"] * 10 <= budget["requests"]
        assert Fraction(phase(budget, "after")["success_rate"]) > 0
        assert budget["recovery_ns"] >= found["no-retry"]["recovery_ns"]


def test_the_summary_prints_one_line_for_each_load_and_policy():
    lines = summary_lines(report())

    assert len(lines) == 3 * 4 + 1
    assert lines[5] == (
        "load=0.5 policy=immediate amplification=3.025 success_rate=0.3250 "
        "wasted_share=0.8920 after_amplification=4.000 after_success_rate=0.0000 "
        "recovery_ns=none"
    )
    assert lines[7].startswith("load=0.5 policy=budget ")
    assert lines[7].endswith(f"recovery_ns={policies('0.5')['budget']['recovery_ns']}")
    assert lines[-1] == (
        f"retry={PINNED_SHA256} rows=3 requests=3000 policies=4 new_measurement=false"
    )
