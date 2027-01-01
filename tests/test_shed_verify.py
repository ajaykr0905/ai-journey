"""Tests of the independent verifier of the load shedding report."""

import ast
import copy
from pathlib import Path

import pytest

from ai_journey import shed_verify
from ai_journey.memory_access_report import report_digest
from ai_journey.shed_config import load_config
from ai_journey.shed_replicas import POLICIES
from ai_journey.shed_report import sealed_report
from ai_journey.shed_verify import ShedVerificationError, verify_report

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/shed.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
REPORT = sealed_report(CONFIG, SOURCE)


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(REPORT), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": REPORT["report_sha256"],
        "rows": 7,
        "requests": 2000,
        "replicas": 4,
        "policies": 7,
    }


def test_the_verifier_imports_rules_and_checks_but_no_builder_code():
    tree = ast.parse(Path(shed_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert shed_verify.ORDER == POLICIES
    assert not imported & {
        "run_shed",
        "ShedRun",
        "arrival_times",
        "offered_arrivals",
        "build_report",
        "sealed_report",
        "run_block",
        "phase_block",
        "service_times",
        "nearest_rank",
    }


def resealed(change):
    report = copy.deepcopy(REPORT)
    change(report)
    report["report_sha256"] = report_digest(report)
    return report


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["rows"][6]["policies"][0].update(reject_rate="0.1000"),
        lambda r: r["rows"][3]["policies"][1].update(goodput_per_s="1.0"),
        lambda r: r["rows"][5]["policies"][6]["phases"][1].update(admitted=1),
        lambda r: r["rows"][0]["policies"][2]["percentiles"][2].update(sojourn_ns=1),
        lambda r: r["rows"][2].update(slot_probability="1/2"),
        lambda r: r["evidence_boundary"].update(new_measurement=True),
        lambda r: r["rules"].update(shed="other"),
        lambda r: r["service"].update(sample_max_ns=1),
        lambda r: r["rows"].pop(),
    ],
)
def test_a_changed_and_resealed_report_is_rejected(change):
    with pytest.raises(ShedVerificationError, match="seal|rebuild"):
        verify_report(resealed(change), SOURCE, config=CONFIG)


def test_a_changed_report_with_the_old_seal_is_rejected():
    # The seal covers the rebuild, so the changed bytes do not match it.
    report = copy.deepcopy(REPORT)
    report["rows"][0]["policies"][0]["within_slo"] += 1

    with pytest.raises(ShedVerificationError, match="rebuild"):
        verify_report(report, SOURCE, config=CONFIG)


def test_other_inputs_are_rejected():
    with pytest.raises(ShedVerificationError, match="JSON object"):
        verify_report([], SOURCE)
    with pytest.raises(ShedVerificationError, match="kind"):
        verify_report({**REPORT, "kind": "speed_drift"}, SOURCE)
    with pytest.raises(ShedVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(REPORT), SOURCE + b" ")
    report = copy.deepcopy(REPORT)
    report["config"]["slo_ns"] = 0
    with pytest.raises(ShedVerificationError, match="config is not valid"):
        verify_report(report, SOURCE)
    other = copy.deepcopy(REPORT)
    other["config"]["slo_ns"] += 1
    with pytest.raises(ShedVerificationError, match="given config"):
        verify_report(other, SOURCE, config=CONFIG)


def rows_with(change):
    rows = copy.deepcopy(REPORT["rows"])
    change(rows)
    return rows


def check(rows):
    from fractions import Fraction

    shed_verify.check_invariants(
        rows,
        CONFIG.requests,
        CONFIG.slo_ns,
        REPORT["service"]["sample_max_ns"],
        Fraction(REPORT["service"]["sample_mean_ns"]),
    )


def test_the_built_rows_keep_each_invariant():
    check(REPORT["rows"])


@pytest.mark.parametrize(
    "change, words",
    [
        (lambda r: r[0]["policies"][1].update(rejected=0), "admitted or rejected"),
        (lambda r: r[1]["policies"][2]["phases"][0].update(admitted=0), "add up"),
        (lambda r: r[2]["policies"][3].update(within_slo=5000), "within the SLO"),
        (lambda r: r[3]["policies"][0].update(rejected=1, admitted=1999), "admit-all"),
        (lambda r: r[6]["policies"][1].update(max_sojourn_ns=4_000_000), "B \\* max"),
        (lambda r: r[6]["policies"][6].update(max_sojourn_ns=6_000_000), "D - mean"),
    ],
)
def test_a_broken_invariant_is_rejected(change, words):
    with pytest.raises(ShedVerificationError, match=words):
        check(rows_with(change))
