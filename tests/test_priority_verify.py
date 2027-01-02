"""Tests of the independent verifier of the priority classes report."""

import ast
import copy
from dataclasses import replace
from pathlib import Path

import pytest

from ai_journey import priority_verify
from ai_journey.memory_access_report import report_digest
from ai_journey.priority_config import load_config
from ai_journey.priority_verify import PriorityVerificationError, verify_report
from test_priority_report import PINNED_SHA256, report

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/priority.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(report()), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": PINNED_SHA256,
        "rows": 9,
        "requests": 2000,
        "shares": 3,
        "policies": 5,
        "conserved": 9,
    }


def test_the_verifier_imports_rules_and_checks_but_no_builder_code():
    tree = ast.parse(Path(priority_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert not imported & {
        "arrival_times",
        "build_report",
        "class_block",
        "class_blocks",
        "class_draw",
        "conservation_block",
        "policy_runs",
        "priority_row",
        "probability_for_load",
        "request_classes",
        "run_central",
        "run_priority",
        "sealed_report",
        "service_times",
        "weighted_mean_wait",
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["rows"][8]["policies"][1]["classes"][1].update(max_wait_ns=1),
        lambda r: r["rows"][8]["policies"][2]["classes"][0].update(mean_wait_ns="1.0"),
        lambda r: r["rows"][4]["policies"][0]["classes"][2]["percentiles"][2].update(
            wait_ns=1
        ),
        lambda r: r["rows"][3]["policies"][4].update(weight=16),
        lambda r: r["rows"][3]["policies"].reverse(),
        lambda r: r["rows"][3]["policies"].pop(),
        lambda r: r["rows"][5]["conservation"].update(holds=False),
        lambda r: r["rows"][5]["conservation"].update(relative_spread="0.0000"),
        lambda r: r["rows"][5]["conservation"]["weighted_mean_wait_ns"][1].update(
            value="1.0"
        ),
        lambda r: r["rows"][6].update(interactive_requests=1000),
        lambda r: r["rows"][6].update(slot_probability="1/2"),
        lambda r: r["rows"][6].update(share=30),
        lambda r: r["rows"].pop(),
        lambda r: r["rules"]["policies"].update(strict="serve batch first"),
        lambda r: r["rules"].update(conservation="no law"),
        lambda r: r["service"].update(drawn_mean_ns="1.0"),
        lambda r: r["evidence_boundary"].update(class_model=False),
        lambda r: r.update(kind="speed_drift"),
    ],
)
def test_a_changed_report_is_refused_even_with_a_new_seal(change):
    changed = copy.deepcopy(report())
    change(changed)
    changed["report_sha256"] = report_digest(changed)

    with pytest.raises(PriorityVerificationError):
        verify_report(changed, SOURCE, config=CONFIG)


def test_a_changed_seal_is_refused():
    changed = copy.deepcopy(report())
    changed["report_sha256"] = "0" * 64

    with pytest.raises(PriorityVerificationError, match="seal"):
        verify_report(changed, SOURCE)


def test_a_changed_source_or_another_config_is_refused():
    with pytest.raises(PriorityVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(report()), SOURCE + b" ")
    other = replace(CONFIG, config_sha256="0" * 64)
    with pytest.raises(PriorityVerificationError, match="given config"):
        verify_report(copy.deepcopy(report()), SOURCE, config=other)


def test_a_report_with_a_bad_config_is_refused():
    changed = copy.deepcopy(report())
    changed["config"]["shares"] = [0]

    with pytest.raises(PriorityVerificationError, match="config is not valid"):
        verify_report(changed, SOURCE)


def test_a_report_that_is_not_an_object_is_refused():
    with pytest.raises(PriorityVerificationError, match="JSON object"):
        verify_report([report()], SOURCE)
