"""Tests of the independent verifier of the speed drift report."""

import ast
import copy
from dataclasses import replace
from pathlib import Path

import pytest

from ai_journey import drift_verify
from ai_journey.drift_config import load_config
from ai_journey.drift_report import LEARNED, REFERENCE, sealed_report
from ai_journey.drift_verify import DriftVerificationError, verify_report
from ai_journey.memory_access_report import report_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/drift.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
REPORT = sealed_report(CONFIG, SOURCE)


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(REPORT), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": REPORT["report_sha256"],
        "rows": 9,
        "requests": 1000,
        "alphas": 3,
        "policies": 4,
        "reference": 4,
    }


def test_the_verifier_imports_rules_and_checks_but_no_builder_code():
    tree = ast.parse(Path(drift_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert drift_verify.LEARNED == LEARNED
    assert drift_verify.REFERENCE == REFERENCE
    assert not imported & {
        "Estimates",
        "Scenario",
        "arrival_times",
        "build_report",
        "change_time",
        "checked_scenario",
        "drift_row",
        "learned_weights",
        "phase_block",
        "phase_requests",
        "probability_for_load",
        "run_drift",
        "run_learned",
        "sealed_report",
        "service_times",
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["rows"][4]["learned"][0]["policies"][0].update(waited=0),
        lambda r: r["rows"][3]["learned"][0]["policies"][3].update(mean_wait_ns="1.0"),
        lambda r: r["rows"][3]["learned"][1]["policies"][3]["phases"][1].update(
            requests_per_replica=[125, 125, 125, 125]
        ),
        lambda r: r["rows"][7]["learned"][2]["policies"][2]["phases"][0]["percentiles"][
            2
        ].update(sojourn_ns=1),
        lambda r: r["rows"][6]["learned"][1]["policies"][1]["phases"][1].update(
            requests=499
        ),
        lambda r: r["rows"][5]["learned"][0]["policies"][0][
            "estimates_at_change_ns"
        ].reverse(),
        lambda r: r["rows"][5]["learned"][2]["policies"][3]["estimates_ns"].__setitem__(
            0, 1
        ),
        lambda r: r["rows"][8]["learned"][2]["policies"][1].update(max_in_replica=1),
        lambda r: r["rows"][1]["learned"][0].update(alpha="0.25"),
        lambda r: r["rows"][1]["learned"].pop(),
        lambda r: r["rows"][2]["reference"][0]["phases"].reverse(),
        lambda r: r["rows"][2]["reference"][3].update(mean_wait_ns="1.0"),
        lambda r: r["rows"][0]["reference"].pop(),
        lambda r: r["rows"][0].update(change_ns=0),
        lambda r: r["rows"][0].update(after=[1, 1, 1, 1]),
        lambda r: r["rows"][6].update(slot_probability="1/2"),
        lambda r: r["rows"][6].update(arrival_span_ns=0),
        lambda r: r["rows"].pop(),
        lambda r: r["rules"]["learned"].update(
            **{"probed-expected-delay": "request i goes to replica 0"}
        ),
        lambda r: r["rules"].update(scenario="the factors never change"),
        lambda r: r["rules"].update(phase="one phase holds each request"),
        lambda r: r["service"].update(drawn_mean_ns="992399.3"),
        lambda r: r["evidence_boundary"].update(speed_change_model=False),
        lambda r: r.update(kind="learned_speeds"),
    ],
)
def test_a_changed_report_is_refused_even_with_a_new_seal(change):
    changed = copy.deepcopy(REPORT)
    change(changed)
    changed["report_sha256"] = report_digest(changed)

    with pytest.raises(DriftVerificationError):
        verify_report(changed, SOURCE, config=CONFIG)


def test_a_changed_seal_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["report_sha256"] = "0" * 64

    with pytest.raises(DriftVerificationError, match="seal"):
        verify_report(changed, SOURCE)


def test_a_changed_source_or_another_config_is_refused():
    with pytest.raises(DriftVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(REPORT), SOURCE + b" ")
    other = replace(CONFIG, config_sha256="0" * 64)
    with pytest.raises(DriftVerificationError, match="given config"):
        verify_report(copy.deepcopy(REPORT), SOURCE, config=other)


def test_a_report_with_a_bad_config_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["config"]["probe_every"] = 1

    with pytest.raises(DriftVerificationError, match="config is not valid"):
        verify_report(changed, SOURCE)


def test_a_report_that_is_not_an_object_is_refused():
    with pytest.raises(DriftVerificationError, match="JSON object"):
        verify_report([REPORT], SOURCE)
