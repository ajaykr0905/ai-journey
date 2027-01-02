"""Tests of the independent verifier of the hedged requests report."""

import ast
import copy
from dataclasses import replace
from pathlib import Path

import pytest

from ai_journey import hedge_verify
from ai_journey.hedge_config import load_config
from ai_journey.hedge_report import sealed_report
from ai_journey.hedge_verify import HedgeVerificationError, verify_report
from ai_journey.memory_access_report import report_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/hedge.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
REPORT = sealed_report(CONFIG, SOURCE)


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(REPORT), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": REPORT["report_sha256"],
        "rows": 12,
        "requests": 1000,
        "delays": 3,
        "modes": 2,
    }


def test_the_verifier_imports_rules_and_checks_but_no_builder_code():
    tree = ast.parse(Path(hedge_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert not imported & {
        "HedgeRun",
        "arrival_times",
        "build_report",
        "copy_index",
        "copy_times",
        "extra_work",
        "hedge_delay",
        "hedge_row",
        "nearest_rank",
        "probability_for_load",
        "run_hedged",
        "run_speeds",
        "sealed_report",
        "service_times",
        "work_block",
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["rows"][0]["hedged"][0].update(hedged=0),
        lambda r: r["rows"][1]["hedged"][1].update(hedge_rate="0.001"),
        lambda r: r["rows"][2]["hedged"][2].update(extra_work="0.0000"),
        lambda r: r["rows"][3]["hedged"][3].update(wasted_ns=0),
        lambda r: r["rows"][4]["hedged"][4].update(copy_wins=1),
        lambda r: r["rows"][5]["hedged"][5]["busy_ns"].reverse(),
        lambda r: r["rows"][6]["hedged"][0]["percentiles"][2].update(sojourn_ns=1),
        lambda r: r["rows"][7]["hedged"][1].update(mode="cancel"),
        lambda r: r["rows"][8]["hedged"].pop(),
        lambda r: r["rows"][9]["delays"][0].update(delay_ns=1),
        lambda r: r["rows"][10]["baseline"].update(mean_sojourn_ns="1.0"),
        lambda r: r["rows"][11]["baseline"].update(busy_total_ns=1),
        lambda r: r["rows"][0].update(capacity="3/1"),
        lambda r: r["rows"][1].update(slot_probability="1/2"),
        lambda r: r["rows"][2].update(arrival_span_ns=0),
        lambda r: r["rows"].pop(),
        lambda r: r["rules"]["modes"].update(cancel="the copy runs on"),
        lambda r: r["rules"].update(copy="the copy takes the same time"),
        lambda r: r["service"].update(copy_mean_ns="1.0"),
        lambda r: r["evidence_boundary"].update(hedge_model=False),
        lambda r: r.update(kind="replica_speeds"),
    ],
)
def test_a_changed_report_is_refused_even_with_a_new_seal(change):
    changed = copy.deepcopy(REPORT)
    change(changed)
    changed["report_sha256"] = report_digest(changed)

    with pytest.raises(HedgeVerificationError):
        verify_report(changed, SOURCE, config=CONFIG)


def test_a_changed_seal_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["report_sha256"] = "0" * 64

    with pytest.raises(HedgeVerificationError, match="seal"):
        verify_report(changed, SOURCE)


def test_a_changed_source_or_another_config_is_refused():
    with pytest.raises(HedgeVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(REPORT), SOURCE + b" ")
    other = replace(CONFIG, config_sha256="0" * 64)
    with pytest.raises(HedgeVerificationError, match="given config"):
        verify_report(copy.deepcopy(REPORT), SOURCE, config=other)


def test_a_report_with_a_bad_config_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["config"]["modes"] = ["both"]

    with pytest.raises(HedgeVerificationError, match="config is not valid"):
        verify_report(changed, SOURCE)


def test_a_report_that_is_not_an_object_is_refused():
    with pytest.raises(HedgeVerificationError, match="JSON object"):
        verify_report([REPORT], SOURCE)
