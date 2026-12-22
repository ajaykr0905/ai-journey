"""Tests of the independent verifier of the replica dispatch report."""

import ast
import copy
from dataclasses import replace
from pathlib import Path

import pytest

from ai_journey import dispatch_verify
from ai_journey.dispatch_config import load_config
from ai_journey.dispatch_replicas import POLICIES
from ai_journey.dispatch_report import sealed_report
from ai_journey.dispatch_stale import STALE_POLICIES
from ai_journey.dispatch_verify import DispatchVerificationError, verify_report
from ai_journey.memory_access_report import report_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/dispatch.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
REPORT = sealed_report(CONFIG, SOURCE)


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(REPORT), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": REPORT["report_sha256"],
        "rows": 12,
        "requests": 1000,
        "policies": 5,
        "least_work_matches_central": 12,
        "stale_blocks": 27,
    }


def test_the_verifier_imports_rules_and_checks_but_no_builder_code():
    tree = ast.parse(Path(dispatch_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert dispatch_verify.ORDER == POLICIES
    assert dispatch_verify.STALE_ORDER == STALE_POLICIES
    assert not imported & {
        "arrival_times",
        "build_report",
        "central_mean_wait",
        "choice",
        "erlang_c",
        "run_central",
        "run_dispatch",
        "run_stale",
        "sample_index",
        "stale_blocks",
        "sealed_report",
        "service_times",
        "split_mean_wait",
        "two_choices",
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["rows"][4]["policies"][0].update(waited=0),
        lambda r: r["rows"][7]["policies"][2].update(mean_wait_ns="1.0"),
        lambda r: r["rows"][7]["policies"][3]["percentiles"][2].update(
            sojourn_ns=1746167
        ),
        lambda r: r["rows"][10]["policies"][1].update(
            requests_per_replica=[126, 124, 125, 125, 125, 125, 125, 125]
        ),
        lambda r: r["rows"][5]["policies"][4].update(max_in_replica=1),
        lambda r: r["rows"][9]["central"].update(max_in_system=1),
        lambda r: r["rows"][8]["central"]["percentiles"][0].update(wait_ns=1),
        lambda r: r["rows"][6]["model"].update(erlang_c="0.000000"),
        lambda r: r["rows"][6]["model"].update(central_mean_wait_ns="0.0"),
        lambda r: r["rows"][6]["model"].update(split_mean_wait_ns="0.0"),
        lambda r: r["rows"][3].update(least_work_matches_central=False),
        lambda r: r["rows"][3].update(offered_erlangs="2.000000"),
        lambda r: r["rows"][2].update(arrival_span_ns=0),
        lambda r: r["rows"][1].update(slot_probability="1/2"),
        lambda r: r["rows"].pop(),
        lambda r: r["rows"][11]["policies"].pop(),
        lambda r: r["rows"][10]["stale"][2]["policies"][0].update(largest_herd=1),
        lambda r: r["rows"][10]["stale"][2]["policies"][3].update(mean_wait_ns="0.0"),
        lambda r: r["rows"][4]["stale"][0]["policies"][1]["percentiles"][2].update(
            sojourn_ns=1
        ),
        lambda r: r["rows"][7]["stale"][1].update(refresh_ns=1000),
        lambda r: r["rows"][5]["stale"].pop(),
        lambda r: r["rows"][0]["stale"].append({"refresh_ns": 100000}),
        lambda r: r["rules"]["stale_policies"].update(
            **{"counted-two-choices": "one random choice"}
        ),
        lambda r: r["rules"].update(board="the board reads at each arrival"),
        lambda r: r["service"].update(drawn_mean_ns="992399.3"),
        lambda r: r["evidence_boundary"].update(server_ran=True),
        lambda r: r["rules"]["policies"].update(random="request i goes to replica 0"),
        lambda r: r["rules"].update(central="last in first out"),
        lambda r: r.update(kind="other"),
    ],
)
def test_a_changed_report_is_refused_even_with_a_new_seal(change):
    changed = copy.deepcopy(REPORT)
    change(changed)
    changed["report_sha256"] = report_digest(changed)

    with pytest.raises(DispatchVerificationError):
        verify_report(changed, SOURCE, config=CONFIG)


def test_a_changed_seal_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["report_sha256"] = "0" * 64

    with pytest.raises(DispatchVerificationError, match="seal"):
        verify_report(changed, SOURCE)


def test_a_changed_source_or_another_config_is_refused():
    with pytest.raises(DispatchVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(REPORT), SOURCE + b" ")
    other = replace(CONFIG, config_sha256="0" * 64)
    with pytest.raises(DispatchVerificationError, match="given config"):
        verify_report(copy.deepcopy(REPORT), SOURCE, config=other)


def test_a_report_with_a_bad_config_is_refused():
    changed = copy.deepcopy(REPORT)
    changed["config"]["replicas"] = [0]

    with pytest.raises(DispatchVerificationError, match="config is not valid"):
        verify_report(changed, SOURCE)
