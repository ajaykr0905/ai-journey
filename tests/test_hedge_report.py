"""Tests of the sealed report of the hedged requests lab."""

from fractions import Fraction
from functools import cache
from pathlib import Path

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_services import service_samples, service_times
from ai_journey.hedge_config import load_config
from ai_journey.hedge_delays import copy_times
from ai_journey.hedge_replicas import MODE_RULES, run_hedged
from ai_journey.hedge_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    build_report,
    sealed_report,
    summary_lines,
)
from ai_journey.latency_tails_quantiles import nearest_rank
from ai_journey.memory_access_report import report_digest
from ai_journey.speeds_replicas import run_speeds

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/hedge.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "e93a498f074a5839124b283b2216d93690169691328f00b1f6bc2fe68dc828a6"


@cache
def report():
    return sealed_report(CONFIG, SOURCE)


def rows():
    return {(tuple(row["fleet"]), row["load"]): row for row in report()["rows"]}


def hedged(row, delay, mode):
    (block,) = [
        item
        for item in row["hedged"]
        if item["delay"] == delay and item["mode"] == mode
    ]
    return block


def p99(block):
    return block["percentiles"][-1]["sojourn_ns"]


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND
    assert found["report_sha256"] == PINNED_SHA256
    assert report_digest(found) == PINNED_SHA256
    assert found["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert EVIDENCE_BOUNDARY["new_measurement"] is False
    assert EVIDENCE_BOUNDARY["server_ran"] is False
    assert found["rules"]["modes"] == MODE_RULES
    assert sealed_report(CONFIG, SOURCE) == found
    assert build_report(CONFIG, SOURCE)["rows"] == found["rows"]


def test_each_row_has_each_delay_and_mode():
    assert len(report()["rows"]) == 12
    for row in report()["rows"]:
        assert [item["delay"] for item in row["delays"]] == ["50", "90", "95"]
        assert [(item["delay"], item["mode"]) for item in row["hedged"]] == [
            (delay, mode) for delay in CONFIG.delays for mode in CONFIG.modes
        ]


def test_the_baseline_is_the_weighted_random_run_of_the_speeds_lab():
    samples = service_samples(CONFIG, SOURCE)
    services = service_times(CONFIG, SOURCE)
    row = rows()[((1, 1, 1, 4), "0.8")]
    arrivals = arrival_times(
        CONFIG.seed, CONFIG.requests, CONFIG.slot_ns, Fraction(row["slot_probability"])
    )
    speeds = run_speeds(
        arrivals, services, (1, 1, 1, 4), "weighted-random", seed=CONFIG.seed
    )

    assert row["baseline"]["busy_ns"] == list(speeds.busy_ns)
    assert p99(row["baseline"]) == nearest_rank(speeds.sojourns, "99")
    for item in row["delays"]:
        assert item["delay_ns"] == nearest_rank(speeds.sojourns, item["delay"])
    copies = copy_times(CONFIG.seed, CONFIG.requests, samples)
    found = run_hedged(
        arrivals,
        services,
        copies,
        (1, 1, 1, 4),
        seed=CONFIG.seed,
        delay_ns=row["delays"][1]["delay_ns"],
        mode="cancel",
    )
    assert hedged(row, "90", "cancel")["busy_ns"] == list(found.busy_ns)


def test_the_hedge_rate_falls_as_the_delay_grows():
    for row in report()["rows"]:
        for mode in CONFIG.modes:
            rates = [
                Fraction(hedged(row, delay, mode)["hedge_rate"])
                for delay in CONFIG.delays
            ]
            assert rates == sorted(rates, reverse=True)


def test_cancel_cuts_the_p99_of_each_row_at_the_p90_delay():
    for row in report()["rows"]:
        assert p99(hedged(row, "90", "cancel")) < p99(row["baseline"])
        block = hedged(row, "90", "cancel")
        assert Fraction(block["extra_work"]) < Fraction(block["hedge_rate"])


def test_no_cancel_at_the_p50_delay_overloads_each_fleet_at_high_load():
    for fleet in CONFIG.fleets:
        for load in ("0.8", "0.95"):
            row = rows()[(fleet, load)]
            block = hedged(row, "50", "no-cancel")
            assert Fraction(block["extra_work"]) > Fraction(9, 10)
            assert p99(block) > 5 * p99(row["baseline"])


def test_the_work_adds_up_in_each_block():
    for row in report()["rows"]:
        assert row["baseline"]["busy_total_ns"] == sum(row["baseline"]["busy_ns"])
        for block in row["hedged"]:
            assert block["busy_total_ns"] == sum(block["busy_ns"])
            assert block["copy_wins"] <= block["hedged"]
            assert block["wasted_ns"] < block["busy_total_ns"]
            if block["mode"] == "no-cancel":
                assert block["busy_total_ns"] >= row["baseline"]["busy_total_ns"]


def test_the_summary_has_one_line_for_each_row_and_the_seal_last():
    lines = summary_lines(report())

    assert len(lines) == 13
    assert lines[0].startswith("fleet=1-1-1-1 load=0.5 p99_sojourn_ns none=")
    assert " d50-cancel=" in lines[0] and " extra_work d50-cancel=" in lines[0]
    assert lines[-1] == (
        f"hedge={PINNED_SHA256} rows=12 requests=1000 delays=3 modes=2 "
        "new_measurement=false"
    )
