"""Tests of the independent verifier of the retry storms report."""

import ast
import copy
from pathlib import Path

import pytest

from ai_journey import retry_verify
from ai_journey.memory_access_report import report_digest
from ai_journey.retry_config import load_config
from ai_journey.retry_policies import POLICIES
from ai_journey.retry_verify import RetryVerificationError, verify_report
from test_retry_report import CONFIG, SOURCE, report

ROOT = Path(__file__).resolve().parents[1]


def resealed(change):
    found = copy.deepcopy(report())
    change(found)
    found["report_sha256"] = report_digest(found)
    return found


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(report()), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": report()["report_sha256"],
        "rows": 3,
        "requests": 3000,
        "policies": 4,
        "recovered": 8,
    }


def test_the_verifier_imports_rules_and_checks_but_no_builder_code():
    tree = ast.parse(Path(retry_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert retry_verify.POLICIES == POLICIES
    assert not imported & {
        "Fleet",
        "RetryBudget",
        "arrival_times",
        "backoff_delay",
        "block",
        "build_report",
        "phase_blocks",
        "probability_for_load",
        "pulse_requests",
        "recovery_ns",
        "retry_row",
        "run_block",
        "run_retry",
        "sample_index",
        "sealed_report",
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["rows"][1]["policies"][3].update(recovery_ns=1),
        lambda r: r["rows"][2]["policies"][1]["phases"][2].update(successes=1),
        lambda r: r["rows"][0]["policies"][0].update(wasted_ns=0),
        lambda r: r["rows"][0].update(pulse_load="0.900"),
        lambda r: r["evidence_boundary"].update(new_measurement=True),
        lambda r: r["rules"].update(recovery="any"),
    ],
)
def test_a_changed_and_resealed_report_is_rejected(change):
    with pytest.raises(RetryVerificationError, match="seal|rebuild"):
        verify_report(resealed(change), SOURCE, config=CONFIG)


def test_a_bad_seal_kind_config_or_source_is_rejected():
    found = copy.deepcopy(report())
    found["report_sha256"] = "0" * 64
    with pytest.raises(RetryVerificationError, match="seal"):
        verify_report(found, SOURCE)
    with pytest.raises(RetryVerificationError, match="kind"):
        verify_report(dict(report(), kind="speed_drift"), SOURCE)
    with pytest.raises(RetryVerificationError, match="config"):
        verify_report(dict(report(), config={}), SOURCE)
    with pytest.raises(RetryVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(report()), SOURCE + b" ")
    other = load_config(ROOT / "config/retry.json")
    object.__setattr__(other, "config_sha256", "f" * 64)
    with pytest.raises(RetryVerificationError, match="given config"):
        verify_report(copy.deepcopy(report()), SOURCE, config=other)
