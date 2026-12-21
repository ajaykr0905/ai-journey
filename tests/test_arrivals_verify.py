"""Tests of the independent verifier of the open-loop arrivals report."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest

from ai_journey.arrivals_config import load_config
from ai_journey.arrivals_report import sealed_report
from ai_journey.arrivals_verify import ArrivalsVerificationError, verify_report
from ai_journey.memory_access_report import report_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/arrivals.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
REPORT = sealed_report(CONFIG, SOURCE)


def test_the_verifier_accepts_the_built_report():
    summary = verify_report(copy.deepcopy(REPORT), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": REPORT["report_sha256"],
        "loads": 4,
        "requests": 400,
        "steady_loads": 3,
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["loads"][1].update(waited=327),
        lambda r: r["loads"][2]["percentiles"][2].update(sojourn_ns=1),
        lambda r: r["loads"][0].update(pk_mean_wait_ns="583290.2"),
        lambda r: r["loads"][3].update(steady_state=True),
        lambda r: r["evidence_boundary"].update(server_ran=True),
        lambda r: r["rules"].update(queue="last in first out"),
        lambda r: r.update(kind="other"),
        lambda r: r["loads"][2]["closed_loop"]["percentiles"][2].update(
            recorded_ns=15913581, hidden_ns=0
        ),
        lambda r: r["loads"][3]["closed_loop"].update(sent_by_schedule_end=400),
        lambda r: r["loads"][1]["closed_loop"].update(max_send_lag_ns=0),
        lambda r: r["loads"][0].pop("closed_loop"),
        lambda r: r["rules"].update(closed_loop="send on time"),
        lambda r: r["loads"][3]["connections"][5].update(hidden_ns=0),
        lambda r: r["loads"][2]["connections"][4].update(delayed_sends=0),
        lambda r: r["loads"][1]["connections"].pop(),
        lambda r: r["loads"][0]["connections"][1].update(connections=3),
        lambda r: r["rules"].update(connections="each connection sends on time"),
        lambda r: r["fixed_concurrency"][5].update(requests_per_s="32206.720"),
        lambda r: r["fixed_concurrency"][3].update(latency_ns=1746167),
        lambda r: r["fixed_concurrency"][0].update(mean_latency_ns="0.0"),
        lambda r: r.pop("fixed_concurrency"),
        lambda r: r["rules"].update(fixed_concurrency="one request at a time"),
    ],
)
def test_a_changed_report_is_refused_even_with_a_new_seal(change):
    changed = copy.deepcopy(REPORT)
    change(changed)
    changed["report_sha256"] = report_digest(changed)

    with pytest.raises(ArrivalsVerificationError):
        verify_report(changed, SOURCE, config=CONFIG)


def test_a_changed_source_or_another_config_is_refused():
    with pytest.raises(ArrivalsVerificationError, match="SHA-256"):
        verify_report(copy.deepcopy(REPORT), SOURCE + b" ")
    other = replace(CONFIG, config_sha256="0" * 64)
    with pytest.raises(ArrivalsVerificationError, match="given config"):
        verify_report(copy.deepcopy(REPORT), SOURCE, config=other)
