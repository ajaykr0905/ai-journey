"""Tests of the sealed report of the learned speeds lab."""

from fractions import Fraction
from functools import cache
from pathlib import Path

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_services import service_times
from ai_journey.learned_config import load_config
from ai_journey.learned_estimate import ESTIMATE_RULE
from ai_journey.learned_replicas import LEARNED_POLICIES, LEARNED_RULES, run_learned
from ai_journey.learned_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    REFERENCE,
    build_report,
    sealed_report,
    summary_lines,
)
from ai_journey.memory_access_report import report_digest
from ai_journey.speeds_config import load_config as load_speeds_config
from ai_journey.speeds_replicas import POLICY_RULES
from ai_journey.speeds_report import sealed_report as sealed_speeds_report

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/learned.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "f9b770f947e1408539fec174152f4223d046bba558eaa92b71d7d7511b02b19b"
EQUAL = (1, 1, 1, 1)
LED = "learned-expected-delay"
LWRR = "learned-weighted-round-robin"
PEAK = "peak-ewma"


@cache
def report():
    return sealed_report(CONFIG, SOURCE)


def rows():
    return {(tuple(row["fleet"]), row["load"]): row for row in report()["rows"]}


def by_name(blocks):
    return {item["policy"]: item for item in blocks}


def learned(row, alpha):
    (block,) = [item for item in row["learned"] if item["alpha"] == alpha]
    return by_name(block["policies"])


def mean_wait(item):
    return Fraction(item["mean_wait_ns"])


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND
    assert found["report_sha256"] == PINNED_SHA256
    assert found["report_sha256"] == report_digest(found)
    assert found["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert found["evidence_boundary"]["new_measurement"] is False
    assert found["evidence_boundary"]["balancer_model"] is True
    assert found["rules"]["estimate"] == ESTIMATE_RULE
    assert found["rules"]["learned"] == LEARNED_RULES
    assert found["rules"]["reference"] == {
        policy: POLICY_RULES[policy] for policy in REFERENCE
    }
    assert build_report(CONFIG, SOURCE) == {
        key: value for key, value in found.items() if key != "report_sha256"
    }


def test_the_rows_cover_each_fleet_each_load_and_each_alpha_in_order():
    assert list(rows()) == [
        (fleet, load) for fleet in CONFIG.fleets for load in ("0.5", "0.8", "0.95")
    ]
    for row in report()["rows"]:
        assert [item["policy"] for item in row["reference"]] == list(REFERENCE)
        assert [item["alpha"] for item in row["learned"]] == ["0.125", "0.5", "1"]
        for block in row["learned"]:
            assert [item["policy"] for item in block["policies"]] == list(
                LEARNED_POLICIES
            )


def test_the_reference_blocks_are_the_blocks_of_the_speeds_report():
    speeds = sealed_speeds_report(
        load_speeds_config(ROOT / "config/speeds.json"),
        SOURCE,
    )
    for row, other in zip(report()["rows"], speeds["rows"]):
        assert row["fleet"] == other["fleet"]
        assert row["load"] == other["load"]
        assert row["slot_probability"] == other["slot_probability"]
        assert row["arrival_span_ns"] == other["arrival_span_ns"]
        found = by_name(other["policies"])
        assert row["reference"] == [found[policy] for policy in REFERENCE]


def test_a_row_states_its_learned_runs():
    fleet = (1, 1, 1, 4)
    row = rows()[(fleet, "0.8")]
    p = Fraction(row["slot_probability"])
    arrivals = arrival_times(CONFIG.seed, CONFIG.requests, CONFIG.slot_ns, p)
    services = service_times(CONFIG, SOURCE)
    for block in row["learned"]:
        for item in block["policies"]:
            found = run_learned(
                arrivals, services, fleet, item["policy"], Fraction(block["alpha"])
            )
            run = found.run
            assert item["estimates_ns"] == list(found.estimates)
            assert item["requests_per_replica"] == list(run.per_replica)
            assert item["busy_ns"] == list(run.busy_ns)
            assert sum(item["busy_ns"]) == sum(
                service * fleet[replica]
                for service, replica in zip(services, run.assigned)
            )
            assert item["waited"] == sum(1 for wait in run.waits if wait)
            assert item["max_in_replica"] == max(run.in_replica) + 1
            assert Fraction(item["mean_sojourn_ns"]) == round(
                Fraction(sum(run.sojourns), CONFIG.requests), 1
            )


def test_a_smaller_alpha_gives_a_shorter_mean_wait_for_two_policies():
    for row in rows().values():
        for policy in (LED, PEAK):
            waits = [mean_wait(learned(row, alpha)[policy]) for alpha in CONFIG.alphas]
            assert waits == sorted(waits)
            assert len(set(waits)) == 3


def test_shortest_queue_waits_less_than_each_learned_policy():
    for row in rows().values():
        queue = mean_wait(by_name(row["reference"])["shortest-queue"])
        for block in row["learned"]:
            for item in block["policies"]:
                assert mean_wait(item) > queue


def test_learned_expected_delay_waits_less_than_the_factor_rule_on_8_slow_rows():
    faster = set()
    for key, row in rows().items():
        expected = mean_wait(by_name(row["reference"])["shortest-expected-delay"])
        if mean_wait(learned(row, "0.125")[LED]) < expected:
            faster.add(key)
    slow = {key for key in rows() if key[0] != EQUAL}
    assert faster == slow - {((1, 1, 1, 4), "0.5")}


def test_each_estimate_of_a_slow_replica_is_above_each_fast_estimate():
    for (fleet, _), row in rows().items():
        if fleet == EQUAL:
            continue
        for item in learned(row, "0.125").values():
            pairs = list(zip(fleet, item["estimates_ns"]))
            slow = [value for factor, value in pairs if factor > 1]
            fast = [value for factor, value in pairs if factor == 1]
            assert min(slow) > max(fast)


def test_the_peak_estimates_include_the_wait():
    for row in rows().values():
        for block in row["learned"]:
            found = by_name(block["policies"])
            assert sum(found[PEAK]["estimates_ns"]) > sum(found[LED]["estimates_ns"])


def test_the_learned_weights_keep_requests_on_the_slow_replica():
    # The factor weights 4, 4, 4 and 1 send 1000 / 13, about 77 requests, there.
    for load in CONFIG.loads:
        row = rows()[((1, 1, 1, 4), load)]
        for alpha in CONFIG.alphas:
            found = learned(row, alpha)
            assert 70 <= found[LWRR]["requests_per_replica"][3] <= 100
            assert found[LED]["requests_per_replica"][3] <= 40


def test_the_summary_gives_four_lines_for_each_row_and_the_seal_last():
    lines = summary_lines(report())

    assert len(lines) == 4 * 12 + 1
    assert lines[16] == (
        "reference fleet=1-1-1-2 load=0.8 mean_wait_ns round-robin=17960616.4 "
        "weighted-round-robin=861775.4 shortest-queue=671897.4 "
        "shortest-expected-delay=825944.2"
    )
    assert lines[17] == (
        "learned fleet=1-1-1-2 load=0.8 alpha=0.125 mean_wait_ns "
        "learned-expected-delay=726614.7 learned-weighted-round-robin=865755.3 "
        "peak-ewma=760599.8 p99_sojourn_ns learned-expected-delay=6041626 "
        "learned-weighted-round-robin=6445291 peak-ewma=6184544"
    )
    assert lines[-1] == (
        f"learned={PINNED_SHA256} rows=12 requests=1000 alphas=3 policies=3 "
        "reference=4 new_measurement=false"
    )
