"""Tests of the sealed report of the priority classes lab."""

from fractions import Fraction
from functools import cache
from pathlib import Path

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_central import run_central
from ai_journey.dispatch_services import service_times
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.memory_access_report import report_digest
from ai_journey.priority_classes import BATCH, INTERACTIVE, request_classes
from ai_journey.priority_config import load_config
from ai_journey.priority_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    sealed_report,
    summary_lines,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/priority.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "f1291b7b21319ebedeeb9417967ed43c49f7c0098b02ab71a852ca59225ee9c4"
POLICIES = ["fifo", "strict", "weighted-2", "weighted-4", "weighted-8"]


@cache
def report():
    return sealed_report(CONFIG, SOURCE)


def rows():
    return {(row["load"], row["share"]): row for row in report()["rows"]}


def block(row, policy, group):
    (found,) = [item for item in row["policies"] if item["policy"] == policy]
    (item,) = [item for item in found["classes"] if item["class"] == group]
    return item


def p99(item):
    return item["percentiles"][-1]["wait_ns"]


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND
    assert found["report_sha256"] == report_digest(found)
    assert found["report_sha256"] == PINNED_SHA256
    assert found["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert found["evidence_boundary"]["new_measurement"] is False


def test_the_report_has_one_row_per_load_and_share_with_each_policy():
    assert list(rows()) == [
        (load, share) for load in CONFIG.loads for share in CONFIG.shares
    ]
    for row in rows().values():
        assert [item["policy"] for item in row["policies"]] == POLICIES
        assert [item["weight"] for item in row["policies"]] == [None, None, 2, 4, 8]


def test_fifo_of_each_row_is_the_central_queue_of_the_dispatch_lab():
    services = service_times(CONFIG, SOURCE)
    for (load, share), row in rows().items():
        p = Fraction(row["slot_probability"])
        arrivals = arrival_times(CONFIG.seed, CONFIG.requests, CONFIG.slot_ns, p)
        central = run_central(arrivals, services, CONFIG.replicas)
        mean = Fraction(sum(central.waits), len(central.waits))
        assert block(row, "fifo", "all")["mean_wait_ns"] == decimal_text(mean, 1)
        classes = request_classes(CONFIG.seed, CONFIG.requests, share)
        assert row["interactive_requests"] == classes.count(INTERACTIVE)


def test_the_conservation_law_holds_in_each_row():
    for row in rows().values():
        assert row["conservation"]["holds"] is True
        assert Fraction(row["conservation"]["relative_spread"]) <= Fraction("0.05")


def test_strict_priority_starves_the_batch_class_at_high_load():
    row = rows()[("0.95", 80)]

    strict = block(row, "strict", BATCH)
    fifo = block(row, "fifo", BATCH)
    assert p99(strict) > 4 * p99(fifo)
    faster = Fraction(block(row, "strict", INTERACTIVE)["mean_wait_ns"])
    assert faster < Fraction(block(row, "fifo", INTERACTIVE)["mean_wait_ns"]) / 2


def test_a_smaller_weight_bounds_the_batch_tail_of_strict_priority():
    row = rows()[("0.95", 80)]

    tails = [p99(block(row, policy, BATCH)) for policy in POLICIES[1:]]
    # strict, then the weights 2, 4 and 8: a larger weight is closer to strict.
    assert tails[1] < tails[2] < tails[3] < tails[0]


def test_the_summary_gives_each_class_and_the_check_of_each_row():
    lines = summary_lines(report())

    assert len(lines) == 3 * len(rows()) + 1
    assert lines[-1] == (
        f"priority={PINNED_SHA256} rows=9 requests=2000 shares=3 policies=5 "
        "conserved=9 new_measurement=false"
    )
    row = rows()[("0.95", 80)]
    index = 3 * list(rows()).index(("0.95", 80))
    interactive, batch, check = lines[index : index + 3]
    assert interactive.startswith("interactive load=0.95 share=80 mean_wait_ns fifo=")
    assert f"strict={p99(block(row, 'strict', BATCH))}" in batch.split("p99_wait_ns")[1]
    assert check.endswith(
        f"relative_spread={row['conservation']['relative_spread']} holds=true"
    )
