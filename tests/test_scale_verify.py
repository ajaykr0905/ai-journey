"""Tests of the independent verifier of the autoscaling report."""

import ast
import copy
from dataclasses import replace
from pathlib import Path

import pytest

from ai_journey import scale_verify
from ai_journey.memory_access_report import report_digest
from ai_journey.scale_config import load_config
from ai_journey.scale_report import sealed_report
from ai_journey.scale_verify import ScaleVerificationError, verify_report

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/scale.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
REPORT = sealed_report(CONFIG, SOURCE)


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(REPORT), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": REPORT["report_sha256"],
        "rows": 14,
        "requests": 5046,
        "static": 2,
        "autoscalers": 3,
        "warmups": 4,
    }


def test_the_verifier_imports_rules_and_checks_but_no_builder_code():
    tree = ast.parse(Path(scale_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert not imported & {
        "FleetRun",
        "arrival_times",
        "build_report",
        "decide",
        "run_fleet",
        "sample_index",
        "sealed_report",
        "signal_value",
        "slot_has_arrival",
        "slot_probability",
        "span_block",
        "step_blocks",
        "step_up_ns",
        "stepped_arrivals",
        "window_block",
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["rows"][0].update(mean_sojourn_ns="1.0"),
        lambda r: r["rows"][1].update(replica_ns=1),
        lambda r: r["rows"][1].update(replica_seconds="1.000"),
        lambda r: r["rows"][3].update(scale_ups=0),
        lambda r: r["rows"][4]["events"].pop(),
        lambda r: r["rows"][4]["events"][0].__setitem__(0, 1),
        lambda r: r["rows"][5].update(max_provisioned=11),
        lambda r: r["rows"][6]["window"]["percentiles"][2].update(sojourn_ns=1),
        lambda r: r["rows"][7]["window"].update(requests=1),
        lambda r: r["rows"][8]["steps"][1].update(replica_ns=0),
        lambda r: r["rows"][9]["steps"].reverse(),
        lambda r: r["rows"][11].update(warmup_ns=0),
        lambda r: r["rows"][11].update(end_ns=0),
        lambda r: r["rows"][12].update(signal="queue"),
        lambda r: r["rows"].pop(),
        lambda r: r["load"].update(requests=5000),
        lambda r: r["load"].update(step_up_ns=0),
        lambda r: r["load"]["slot_probabilities"].pop(),
        lambda r: r["rules"].update(scale="a removed replica stops at once"),
        lambda r: r["rules"].update(window="the window is the whole run"),
        lambda r: r["service"].update(drawn_mean_ns="1.0"),
        lambda r: r["evidence_boundary"].update(warmup_model=False),
        lambda r: r.update(kind="speed_drift"),
    ],
)
def test_a_changed_report_is_refused_even_with_a_new_seal(change):
    changed = copy.deepcopy(REPORT)
    change(changed)
    changed["report_sha256"] = report_digest(changed)

    with pytest.raises(ScaleVerificationError):
        verify_report(changed, SOURCE, config=CONFIG)


def test_a_changed_seal_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["report_sha256"] = "0" * 64

    with pytest.raises(ScaleVerificationError, match="seal"):
        verify_report(changed, SOURCE)


def test_a_changed_source_or_another_config_is_refused():
    with pytest.raises(ScaleVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(REPORT), SOURCE + b" ")
    other = replace(CONFIG, config_sha256="0" * 64)
    with pytest.raises(ScaleVerificationError, match="given config"):
        verify_report(copy.deepcopy(REPORT), SOURCE, config=other)


def test_a_report_with_a_bad_config_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["config"]["initial_replicas"] = 0

    with pytest.raises(ScaleVerificationError, match="config is not valid"):
        verify_report(changed, SOURCE)


def test_a_report_that_is_not_an_object_is_refused():
    with pytest.raises(ScaleVerificationError, match="JSON object"):
        verify_report([REPORT], SOURCE)
