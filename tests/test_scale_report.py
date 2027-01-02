"""Tests of the sealed report of the autoscaling lab."""

from fractions import Fraction
from functools import cache
from pathlib import Path

from ai_journey.dispatch_services import service_samples
from ai_journey.memory_access_report import report_digest
from ai_journey.scale_config import load_config
from ai_journey.scale_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    build_report,
    sealed_report,
    summary_lines,
)
from ai_journey.scale_schedule import stepped_arrivals

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/scale.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "f848b2bec8a71ef3b3ed5f52e602044b95312e440d8c51bc81ebdf72b735d87c"
MS = 10**6


@cache
def report():
    return sealed_report(CONFIG, SOURCE)


def rows():
    return {(row["fleet"], row["warmup_ns"]): row for row in report()["rows"]}


def p99(block):
    return block["percentiles"][-1]["sojourn_ns"]


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND == "autoscaling"
    assert found["report_sha256"] == report_digest(found) == PINNED_SHA256
    assert found == sealed_report(CONFIG, SOURCE)
    assert build_report(CONFIG, SOURCE)["rows"] == found["rows"]


def test_the_evidence_boundary_makes_no_new_claim():
    boundary = report()["evidence_boundary"]

    assert boundary == EVIDENCE_BOUNDARY
    assert boundary["new_measurement"] is False
    assert boundary["server_ran"] is False
    assert boundary["autoscaler_model"] is True
    assert boundary["warmup_model"] is True
    assert boundary["kubernetes"] is False
    assert "Day 87" in boundary["statement"]


def test_the_load_block_gives_the_steps_of_the_arrivals():
    load = report()["load"]
    samples = service_samples(CONFIG, SOURCE)
    arrivals = stepped_arrivals(CONFIG.seed, CONFIG.steps, CONFIG.slot_ns, samples)

    assert load["requests"] == len(arrivals) == 5046
    assert load["schedule_end_ns"] == 1500 * MS
    assert load["step_up_ns"] == 500 * MS
    assert load["mean_offered"] == "10/3"
    assert load["peak_offered"] == "6/1"
    assert Fraction(load["slot_probabilities"][1]) == 3 * Fraction(
        load["slot_probabilities"][0]
    )


def test_there_is_one_row_per_static_fleet_and_per_autoscaler_and_warm_up():
    found = report()["rows"]

    assert len(found) == 2 + 3 * 4
    assert [row["fleet"] for row in found[:2]] == ["static-mean", "static-peak"]
    for row in found:
        assert sum(step["requests"] for step in row["steps"]) == 5046
        assert sum(step["replica_ns"] for step in row["steps"]) <= row["replica_ns"]
        assert row["scale_ups"] + row["scale_downs"] == len(row["events"])
        assert row["max_provisioned"] <= 10


def test_a_static_fleet_costs_its_size_times_the_run():
    for name, size in (("static-mean", 4), ("static-peak", 8)):
        row = rows()[(name, None)]
        assert row["events"] == []
        assert row["replica_ns"] == size * row["end_ns"]
        assert row["max_provisioned"] == size


def test_the_fleet_sized_for_the_mean_queues_in_the_high_step():
    mean, peak = rows()[("static-mean", None)], rows()[("static-peak", None)]

    # 4 replicas get 6 replicas of work for 500 ms, so the queue grows.
    assert p99(mean) > 100 * p99(peak)
    assert p99(mean["steps"][1]) > 200 * MS
    assert p99(peak) < 3 * MS
    # The fleet for the mean runs longer, to the finish of its backlog.
    assert mean["end_ns"] > peak["end_ns"] >= 1500 * MS
    assert mean["replica_ns"] * 2 > peak["replica_ns"]


def test_each_autoscaler_costs_less_than_the_fleet_for_the_peak():
    peak = rows()[("static-peak", None)]["replica_ns"]

    for row in report()["rows"][2:]:
        assert row["replica_ns"] < peak
        assert row["scale_ups"] >= 1


def test_a_longer_warm_up_raises_the_p99_after_the_step_up():
    warmups = CONFIG.warmups_ns
    for name in ("queue-1", "busy-90"):
        tails = [p99(rows()[(name, warmup)]["window"]) for warmup in warmups]
        assert tails == sorted(tails), name
        assert tails[-1] > 8 * tails[0]
    tails = [p99(rows()[("queue-3", warmup)]["window"]) for warmup in warmups]
    assert tails[:3] == sorted(tails[:3])


def test_the_summary_prints_one_line_per_row_and_the_seal_last():
    lines = summary_lines(report())

    assert len(lines) == 15
    assert lines[0].startswith("static fleet=static-mean warmup_ns=none ")
    assert lines[2].startswith("autoscaler fleet=queue-1 warmup_ns=0 ")
    row = rows()[("busy-90", 150 * MS)]
    assert lines[13] == (
        f"autoscaler fleet=busy-90 warmup_ns={150 * MS} "
        f"mean_sojourn_ns={row['mean_sojourn_ns']} "
        f"p99_sojourn_ns={p99(row)} window_p99_sojourn_ns={p99(row['window'])} "
        f"replica_seconds={row['replica_seconds']} "
        f"scale_events={len(row['events'])}"
    )
    assert lines[-1] == (
        f"scale={PINNED_SHA256} rows=14 requests=5046 static=2 autoscalers=3 "
        "warmups=4 new_measurement=false"
    )
