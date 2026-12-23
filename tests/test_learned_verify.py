"""Tests of the independent verifier of the learned speeds report."""

import ast
import copy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import learned_verify
from ai_journey.learned_config import load_config
from ai_journey.learned_replicas import LEARNED_POLICIES
from ai_journey.learned_report import REFERENCE, sealed_report
from ai_journey.learned_verify import LearnedVerificationError, verify_report
from ai_journey.memory_access_report import report_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/learned.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
REPORT = sealed_report(CONFIG, SOURCE)


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(REPORT), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": REPORT["report_sha256"],
        "rows": 12,
        "requests": 1000,
        "alphas": 3,
        "policies": 3,
        "reference": 4,
    }


def test_the_verifier_imports_rules_and_checks_but_no_builder_code():
    tree = ast.parse(Path(learned_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert learned_verify.LEARNED == LEARNED_POLICIES
    assert learned_verify.REFERENCE == REFERENCE
    assert not imported & {
        "Estimates",
        "arrival_times",
        "build_report",
        "learned_row",
        "learned_weights",
        "probability_for_load",
        "run_learned",
        "run_speeds",
        "sealed_report",
        "service_times",
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Fraction(5, 2), 2),
        (Fraction(7, 2), 4),
        (Fraction(-5, 2), -2),
        (Fraction(-7, 2), -4),
        (Fraction(-1, 3), 0),
        (Fraction(-2, 3), -1),
        (Fraction(10), 10),
    ],
)
def test_the_half_even_rounding_matches_python_round(value, expected):
    assert learned_verify._half_even(value) == expected == round(value)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["rows"][4]["learned"][0]["policies"][0].update(waited=0),
        lambda r: r["rows"][7]["learned"][1]["policies"][1].update(mean_wait_ns="1.0"),
        lambda r: r["rows"][7]["learned"][2]["policies"][2]["percentiles"][2].update(
            sojourn_ns=1
        ),
        lambda r: r["rows"][10]["learned"][0]["policies"][1].update(
            requests_per_replica=[250, 250, 250, 250]
        ),
        lambda r: r["rows"][10]["learned"][1]["policies"][0]["busy_ns"].reverse(),
        lambda r: r["rows"][9]["learned"][0]["policies"][2]["estimates_ns"].reverse(),
        lambda r: r["rows"][9]["learned"][2]["policies"][0]["estimates_ns"].__setitem__(
            0, 1
        ),
        lambda r: r["rows"][5]["learned"][2]["policies"][2].update(max_in_replica=1),
        lambda r: r["rows"][3]["learned"][0].update(alpha="0.25"),
        lambda r: r["rows"][3]["learned"].pop(),
        lambda r: r["rows"][6]["reference"][3].update(mean_wait_ns="1.0"),
        lambda r: r["rows"][6]["reference"].pop(),
        lambda r: r["rows"][2].update(arrival_span_ns=0),
        lambda r: r["rows"][1].update(slot_probability="1/2"),
        lambda r: r["rows"].pop(),
        lambda r: r["rules"]["learned"].update(
            **{"peak-ewma": "request i goes to replica 0"}
        ),
        lambda r: r["rules"].update(estimate="each estimate is 1"),
        lambda r: r["rules"].update(response="the balancer sees no response"),
        lambda r: r["service"].update(drawn_mean_ns="992399.3"),
        lambda r: r["evidence_boundary"].update(balancer_model=False),
        lambda r: r.update(kind="replica_speeds"),
    ],
)
def test_a_changed_report_is_refused_even_with_a_new_seal(change):
    changed = copy.deepcopy(REPORT)
    change(changed)
    changed["report_sha256"] = report_digest(changed)

    with pytest.raises(LearnedVerificationError):
        verify_report(changed, SOURCE, config=CONFIG)


def test_a_changed_seal_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["report_sha256"] = "0" * 64

    with pytest.raises(LearnedVerificationError, match="seal"):
        verify_report(changed, SOURCE)


def test_a_changed_source_or_another_config_is_refused():
    with pytest.raises(LearnedVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(REPORT), SOURCE + b" ")
    other = replace(CONFIG, config_sha256="0" * 64)
    with pytest.raises(LearnedVerificationError, match="given config"):
        verify_report(copy.deepcopy(REPORT), SOURCE, config=other)


def test_a_report_with_a_bad_config_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["config"]["alphas"] = ["0.5", "0.125"]

    with pytest.raises(LearnedVerificationError, match="config is not valid"):
        verify_report(changed, SOURCE)
