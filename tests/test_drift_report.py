"""Tests of the sealed report of the speed drift lab."""

from fractions import Fraction
from functools import cache
from pathlib import Path

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_services import service_times
from ai_journey.drift_config import load_config
from ai_journey.drift_phases import PHASE_RULE, PHASES
from ai_journey.drift_replicas import LEARNED_RULES, REFERENCE_RULES, run_drift
from ai_journey.drift_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    LEARNED,
    REFERENCE,
    build_report,
    sealed_report,
    summary_lines,
)
from ai_journey.drift_schedule import SCENARIO_RULE
from ai_journey.learned_config import load_config as load_learned_config
from ai_journey.learned_replicas import run_learned
from ai_journey.learned_report import sealed_report as sealed_learned_report
from ai_journey.memory_access_report import report_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/drift.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "9c5b8aba83b0384f97355d04ef0b5a388abeeff5903b010f149f06729aa27ead"
LED = "learned-expected-delay"
PROBED = "probed-expected-delay"


@cache
def report():
    return sealed_report(CONFIG, SOURCE)


def rows():
    return {(row["scenario"], row["load"]): row for row in report()["rows"]}


def by_name(blocks):
    return {item["policy"]: item for item in blocks}


def learned(row, alpha):
    (block,) = [item for item in row["learned"] if item["alpha"] == alpha]
    return by_name(block["policies"])


def phase(item, name):
    (block,) = [found for found in item["phases"] if found["phase"] == name]
    return block


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND
    assert found["report_sha256"] == PINNED_SHA256
    assert found["report_sha256"] == report_digest(found)
    assert found["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert found["evidence_boundary"]["new_measurement"] is False
    assert found["evidence_boundary"]["speed_change_model"] is True
    assert found["rules"]["scenario"] == SCENARIO_RULE
    assert found["rules"]["phase"] == PHASE_RULE
    assert found["rules"]["reference"] == REFERENCE_RULES
    assert found["rules"]["learned"] == LEARNED_RULES
    assert build_report(CONFIG, SOURCE) == {
        key: value for key, value in found.items() if key != "report_sha256"
    }


def test_the_rows_cover_each_scenario_each_load_and_each_alpha_in_order():
    assert list(rows()) == [
        (scenario.name, load)
        for scenario in CONFIG.scenarios
        for load in ("0.5", "0.8", "0.95")
    ]
    for row in report()["rows"]:
        assert [item["policy"] for item in row["reference"]] == list(REFERENCE)
        assert [item["alpha"] for item in row["learned"]] == ["0.125", "0.5", "1"]
        for block in row["learned"]:
            assert [item["policy"] for item in block["policies"]] == list(LEARNED)
        for item in row["reference"] + row["learned"][0]["policies"]:
            assert [block["phase"] for block in item["phases"]] == list(PHASES)
            assert [block["requests"] for block in item["phases"]] == [500, 500]


def test_each_load_draws_the_arrivals_of_the_fleet_1_1_1_4_of_the_learned_lab():
    other = sealed_learned_report(
        load_learned_config(ROOT / "config/learned.json"), SOURCE
    )
    slow = {row["load"]: row for row in other["rows"] if row["fleet"] == [1, 1, 1, 4]}
    for row in report()["rows"]:
        assert row["slot_probability"] == slow[row["load"]]["slot_probability"]
        assert row["arrival_span_ns"] == slow[row["load"]]["arrival_span_ns"]


def test_a_row_states_its_runs_and_its_change_time():
    scenario = CONFIG.scenarios[1]
    row = rows()[(scenario.name, "0.8")]
    p = Fraction(row["slot_probability"])
    arrivals = arrival_times(CONFIG.seed, CONFIG.requests, CONFIG.slot_ns, p)
    services = service_times(CONFIG, SOURCE)

    assert row["change_ns"] == arrivals[CONFIG.change_request]
    assert (row["before"], row["after"]) == ([1, 1, 1, 4], [1, 1, 1, 1])
    for block in row["learned"]:
        alpha = Fraction(block["alpha"])
        for item in block["policies"]:
            probe = CONFIG.probe_every if item["policy"] == PROBED else None
            run = run_drift(
                arrivals,
                services,
                scenario,
                row["change_ns"],
                item["policy"],
                alpha=alpha,
                probe_every=probe,
            )
            assert item["estimates_at_change_ns"] == list(run.estimates_at_change)
            assert item["estimates_ns"] == list(run.estimates)
            assert item["requests_per_replica"] == list(run.per_replica)
            assert item["busy_ns"] == list(run.busy_ns)
            assert item["max_in_replica"] == max(run.in_replica) + 1
            before, after = item["phases"]
            assert [
                x + y
                for x, y in zip(
                    before["requests_per_replica"], after["requests_per_replica"]
                )
            ] == item["requests_per_replica"]
            if item["policy"] == LED:
                # Before the change, the fleet is the fleet 1-1-1-4 of the
                # learned lab, so the first requests go to the same replicas.
                other = run_learned(arrivals, services, (1, 1, 1, 4), LED, alpha)
                assert run.assigned[:500] == other.run.assigned[:500]


def test_no_learned_policy_sends_a_request_to_a_replica_without_a_response():
    # Each replica sends a response before the change in each learned run.
    for row in report()["rows"]:
        for block in row["learned"]:
            for item in block["policies"]:
                assert None not in item["estimates_at_change_ns"]


def test_the_summary_gives_four_lines_for_each_row_and_the_seal_last():
    lines = summary_lines(report())

    assert len(lines) == 4 * 9 + 1
    assert lines[16] == (
        "reference scenario=recovery load=0.8 after_mean_wait_ns "
        "stale-weighted-round-robin=1264607.7 shortest-queue=316786.9 "
        "stale-expected-delay=1193834.6 current-expected-delay=316661.2"
    )
    assert lines[17] == (
        "learned scenario=recovery load=0.8 alpha=0.125 after_mean_wait_ns "
        "learned-expected-delay=502794.0 learned-weighted-round-robin=423470.3 "
        "peak-ewma=344398.1 probed-expected-delay=364432.6 "
        "after_p99_sojourn_ns learned-expected-delay=3996706 "
        "learned-weighted-round-robin=3874250 peak-ewma=3562126 "
        "probed-expected-delay=3627124"
    )
    assert lines[-1] == (
        f"drift={PINNED_SHA256} rows=9 requests=1000 alphas=3 policies=4 "
        "reference=4 new_measurement=false"
    )
