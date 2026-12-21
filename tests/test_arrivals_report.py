"""Tests of the sealed report of the open-loop arrivals lab."""

from pathlib import Path

from ai_journey.arrivals_config import load_config
from ai_journey.arrivals_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    build_report,
    sealed_report,
    summary_lines,
)
from ai_journey.memory_access_report import report_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/arrivals.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "5a21b0753dc6b696be01e0cae20d85a438b4099f2b83760425a3a4b9acc1ffa1"


def report():
    return sealed_report(CONFIG, SOURCE)


def rows():
    return {row["load"]: row for row in report()["loads"]}


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND
    assert found["report_sha256"] == PINNED_SHA256
    assert found["report_sha256"] == report_digest(found)
    assert found["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert build_report(CONFIG, SOURCE) == {
        key: value for key, value in found.items() if key != "report_sha256"
    }


def test_the_service_percentiles_are_the_same_at_each_load():
    services = {
        tuple(item["service_ns"] for item in row["percentiles"])
        for row in rows().values()
    }

    assert services == {(991250, 1579459, 1746167)}


def test_the_wait_and_the_tail_grow_with_the_load():
    found = rows()
    loads = ("0.5", "0.8", "0.95", "1.1")
    p99 = [found[load]["percentiles"][-1]["sojourn_ns"] for load in loads]
    waited = [found[load]["waited"] for load in loads]

    assert p99 == sorted(p99)
    assert waited == [194, 328, 374, 399]
    # At the load 0.8, a client sees a p99 more than six times the service p99.
    assert p99[1] == 11175459 and p99[1] > 6 * 1746167


def test_the_pk_mean_wait_is_given_only_below_full_load():
    found = rows()

    assert [found[load]["steady_state"] for load in found] == [True, True, True, False]
    assert found["1.1"]["pk_mean_wait_ns"] is None
    assert found["0.8"]["pk_mean_wait_ns"] == "2333160.4"
    assert found["0.8"]["mean_wait_ns"] == "2376226.8"
    # Near full load, 400 requests do not reach the steady state.
    assert found["0.95"]["mean_wait_ns"] == "4993858.1"
    assert found["0.95"]["pk_mean_wait_ns"] == "11082511.9"


def test_the_busy_fraction_is_near_the_offered_load():
    found = rows()

    assert found["0.5"]["busy_fraction"] == "0.501691"
    assert found["1.1"]["busy_fraction"] == "1.000000"


def test_the_summary_lines():
    lines = summary_lines(report())

    assert len(lines) == 5
    assert lines[1] == (
        "arrivals load=0.8 waited=328 max_in_system=12 mean_wait_ns=2376226.8 "
        "pk_mean_wait_ns=2333160.4 p99 service_ns=1746167 sojourn_ns=11175459"
    )
    assert lines[-1] == (
        f"arrivals={PINNED_SHA256} loads=4 requests=400 steady_loads=3 "
        "new_measurement=false"
    )
