"""Tests of the independent verifier of the replica speeds report."""

import ast
import copy
from dataclasses import replace
from pathlib import Path

import pytest

from ai_journey import speeds_verify
from ai_journey.memory_access_report import report_digest
from ai_journey.speeds_config import load_config
from ai_journey.speeds_replicas import POLICIES
from ai_journey.speeds_report import sealed_report
from ai_journey.speeds_verify import SpeedsVerificationError, verify_report

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/speeds.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
REPORT = sealed_report(CONFIG, SOURCE)


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(REPORT), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": REPORT["report_sha256"],
        "rows": 12,
        "requests": 1000,
        "policies": 8,
        "unstable_equal_splits": 7,
    }


def test_the_verifier_imports_rules_and_checks_but_no_builder_code():
    tree = ast.parse(Path(speeds_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert speeds_verify.ORDER == POLICIES
    assert not imported & {
        "arrival_times",
        "build_report",
        "capacity",
        "choice",
        "probability_for_load",
        "replica_loads",
        "run_speeds",
        "sample_index",
        "sealed_report",
        "service_times",
        "speeds_row",
        "split_mean_wait",
        "split_waits",
        "weights",
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["rows"][4]["policies"][0].update(waited=0),
        lambda r: r["rows"][7]["policies"][2].update(mean_wait_ns="1.0"),
        lambda r: r["rows"][7]["policies"][5].update(mean_sojourn_ns="1.0"),
        lambda r: r["rows"][7]["policies"][3]["percentiles"][2].update(
            sojourn_ns=1746167
        ),
        lambda r: r["rows"][10]["policies"][3].update(
            requests_per_replica=[250, 250, 250, 250]
        ),
        lambda r: r["rows"][10]["policies"][7]["busy_ns"].reverse(),
        lambda r: r["rows"][5]["policies"][6].update(max_in_replica=1),
        lambda r: r["rows"][6]["model"]["equal"].update(mean_wait_ns="0.0"),
        lambda r: r["rows"][6]["model"]["equal"].update(mean_wait_ns=None),
        lambda r: r["rows"][9]["model"]["equal"].update(mean_wait_ns="1.0"),
        lambda r: r["rows"][9]["model"]["equal"]["replica_loads"].reverse(),
        lambda r: r["rows"][9].update(least_mean_sojourn="least-work"),
        lambda r: r["rows"][3].update(capacity="4/1"),
        lambda r: r["rows"][3].update(weights=[1, 1, 1, 1]),
        lambda r: r["rows"][2].update(arrival_span_ns=0),
        lambda r: r["rows"][1].update(slot_probability="1/2"),
        lambda r: r["rows"].pop(),
        lambda r: r["rows"][11]["policies"].pop(),
        lambda r: r["rules"]["policies"].update(
            **{"earliest-finish": "request i goes to replica 0"}
        ),
        lambda r: r["rules"].update(fleet="every replica has the factor 1"),
        lambda r: r["rules"].update(model="no model"),
        lambda r: r["service"].update(drawn_mean_ns="992399.3"),
        lambda r: r["evidence_boundary"].update(speed_factors_model=False),
        lambda r: r.update(kind="replica_dispatch"),
    ],
)
def test_a_changed_report_is_refused_even_with_a_new_seal(change):
    changed = copy.deepcopy(REPORT)
    change(changed)
    changed["report_sha256"] = report_digest(changed)

    with pytest.raises(SpeedsVerificationError):
        verify_report(changed, SOURCE, config=CONFIG)


def test_a_changed_seal_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["report_sha256"] = "0" * 64

    with pytest.raises(SpeedsVerificationError, match="seal"):
        verify_report(changed, SOURCE)


def test_a_changed_source_or_another_config_is_refused():
    with pytest.raises(SpeedsVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(REPORT), SOURCE + b" ")
    other = replace(CONFIG, config_sha256="0" * 64)
    with pytest.raises(SpeedsVerificationError, match="given config"):
        verify_report(copy.deepcopy(REPORT), SOURCE, config=other)


def test_a_report_with_a_bad_config_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["config"]["fleets"] = [[0, 1]]

    with pytest.raises(SpeedsVerificationError, match="config is not valid"):
        verify_report(changed, SOURCE)
