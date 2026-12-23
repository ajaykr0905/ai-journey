"""Tests of the sealed report of the replica speeds lab."""

from fractions import Fraction
from functools import cache
from pathlib import Path

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_load import probability_for_load as dispatch_probability
from ai_journey.dispatch_replicas import run_dispatch
from ai_journey.dispatch_services import service_samples, service_times
from ai_journey.memory_access_report import report_digest
from ai_journey.speeds_config import load_config
from ai_journey.speeds_replicas import POLICIES, POLICY_RULES, run_speeds
from ai_journey.speeds_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    build_report,
    fleet_text,
    sealed_report,
    summary_lines,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/speeds.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "91064d62d97126f7cd57b74dd27d892fe1d87e9531350c162708158954be47db"
EQUAL = (1, 1, 1, 1)
# The equal split puts the slow replicas at a load of 1 or more here.
UNSTABLE_EQUAL = {
    ((1, 1, 1, 2), "0.8"),
    ((1, 1, 1, 2), "0.95"),
    ((1, 1, 2, 2), "0.8"),
    ((1, 1, 2, 2), "0.95"),
    ((1, 1, 1, 4), "0.5"),
    ((1, 1, 1, 4), "0.8"),
    ((1, 1, 1, 4), "0.95"),
}


@cache
def report():
    return sealed_report(CONFIG, SOURCE)


def rows():
    return {(tuple(row["fleet"]), row["load"]): row for row in report()["rows"]}


def policies(row):
    return {item["policy"]: item for item in row["policies"]}


def without_name(item):
    return {key: value for key, value in item.items() if key != "policy"}


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND
    assert found["report_sha256"] == PINNED_SHA256
    assert found["report_sha256"] == report_digest(found)
    assert found["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert found["evidence_boundary"]["new_measurement"] is False
    assert found["evidence_boundary"]["speed_factors_model"] is True
    assert found["rules"]["policies"] == POLICY_RULES
    assert build_report(CONFIG, SOURCE) == {
        key: value for key, value in found.items() if key != "report_sha256"
    }


def test_the_rows_cover_each_fleet_and_each_load_in_order():
    assert list(rows()) == [
        (fleet, load) for fleet in CONFIG.fleets for load in ("0.5", "0.8", "0.95")
    ]
    for row in report()["rows"]:
        assert [item["policy"] for item in row["policies"]] == list(POLICIES)
        assert Fraction(row["capacity"]) == sum(
            Fraction(1, factor) for factor in row["fleet"]
        )
        assert len({w * f for w, f in zip(row["weights"], row["fleet"])}) == 1


def test_the_equal_fleet_gives_the_four_replica_rows_of_the_dispatch_lab():
    samples = service_samples(CONFIG, SOURCE)
    services = service_times(CONFIG, SOURCE)
    for load in CONFIG.loads:
        row = rows()[(EQUAL, load)]
        p = Fraction(row["slot_probability"])
        assert p == dispatch_probability(Fraction(load), 4, CONFIG.slot_ns, samples)
        assert row["model"]["equal"] == row["model"]["weighted"]
        arrivals = arrival_times(CONFIG.seed, CONFIG.requests, CONFIG.slot_ns, p)
        found = policies(row)
        for policy in ("random", "round-robin", "shortest-queue", "least-work"):
            run = run_dispatch(arrivals, services, 4, policy, seed=CONFIG.seed)
            assert found[policy]["requests_per_replica"] == list(run.per_replica)
            assert Fraction(found[policy]["mean_wait_ns"]) == round(
                Fraction(sum(run.waits), CONFIG.requests), 1
            )


def test_each_speed_aware_policy_reduces_to_its_blind_form_on_equal_replicas():
    pairs = {
        "weighted-random": "random",
        "weighted-round-robin": "round-robin",
        "shortest-expected-delay": "shortest-queue",
        "earliest-finish": "least-work",
    }
    for load in CONFIG.loads:
        found = policies(rows()[(EQUAL, load)])
        for aware, blind in pairs.items():
            assert without_name(found[aware]) == without_name(found[blind])


def test_the_equal_split_overloads_the_slow_replicas_in_the_expected_rows():
    for key, row in rows().items():
        equal, weighted = row["model"]["equal"], row["model"]["weighted"]
        overloaded = any(Fraction(item) >= 1 for item in equal["replica_loads"])
        assert overloaded == (key in UNSTABLE_EQUAL)
        assert (equal["mean_wait_ns"] is None) == overloaded
        # The weighted split gives each replica the load of the fleet.
        assert {Fraction(item) for item in weighted["replica_loads"]} == {
            Fraction(row["load"])
        }
        assert weighted["mean_wait_ns"] is not None


def test_the_blind_splits_wait_longer_than_weighted_random_when_overloaded():
    for key in UNSTABLE_EQUAL:
        mean = {
            name: Fraction(item["mean_wait_ns"])
            for name, item in policies(rows()[key]).items()
        }
        # The smallest ratio is 3.7, for random on 1-1-1-2 at the load 0.95.
        assert mean["random"] > 3 * mean["weighted-random"]
        assert mean["round-robin"] > 3 * mean["weighted-random"]


def test_a_row_states_its_runs():
    fleet = (1, 1, 1, 4)
    row = rows()[(fleet, "0.8")]
    p = Fraction(row["slot_probability"])
    arrivals = arrival_times(CONFIG.seed, CONFIG.requests, CONFIG.slot_ns, p)
    services = service_times(CONFIG, SOURCE)
    sojourns = {}
    for item in row["policies"]:
        run = run_speeds(arrivals, services, fleet, item["policy"], seed=CONFIG.seed)
        assert item["requests_per_replica"] == list(run.per_replica)
        assert item["busy_ns"] == list(run.busy_ns)
        assert sum(item["busy_ns"]) == sum(
            service * fleet[replica] for service, replica in zip(services, run.assigned)
        )
        assert item["waited"] == sum(1 for wait in run.waits if wait)
        assert item["max_in_replica"] == max(run.in_replica) + 1
        assert Fraction(item["mean_sojourn_ns"]) == round(
            Fraction(sum(run.sojourns), CONFIG.requests), 1
        )
        sojourns[item["policy"]] = sum(run.sojourns)
    assert row["least_mean_sojourn"] == min(sojourns, key=sojourns.get)
    assert row["arrival_span_ns"] == arrivals[-1] - arrivals[0]


def test_weighted_round_robin_follows_the_weights_within_one_request():
    for (fleet, _), row in rows().items():
        counts = policies(row)["weighted-round-robin"]["requests_per_replica"]
        total = sum(row["weights"])
        for count, weight in zip(counts, row["weights"]):
            assert abs(count - Fraction(CONFIG.requests * weight, total)) < 1


def test_the_summary_gives_two_lines_for_each_row_and_the_seal_last():
    lines = summary_lines(report())

    assert len(lines) == 2 * 12 + 1
    assert fleet_text([1, 1, 1, 4]) == "1-1-1-4"
    assert lines[14] == (
        "speeds fleet=1-1-2-2 load=0.8 mean_wait_ns random=22180068.0 "
        "round-robin=19330710.9 weighted-random=2713559.3 "
        "weighted-round-robin=1073938.0 shortest-queue=773209.9 "
        "shortest-expected-delay=1142484.8 least-work=702538.9 "
        "earliest-finish=905473.2 equal_model=unstable weighted_model=3105932.5"
    )
    assert lines[19] == (
        "tail fleet=1-1-1-4 load=0.5 p99 sojourn_ns random=276420964 "
        "round-robin=386039996 weighted-random=9496168 "
        "weighted-round-robin=6317836 shortest-queue=6621164 "
        "shortest-expected-delay=2992709 least-work=6317836 "
        "earliest-finish=2693001 least_mean_sojourn=earliest-finish"
    )
    assert lines[-1] == (
        f"speeds={PINNED_SHA256} rows=12 requests=1000 policies=8 "
        "unstable_equal_splits=7 new_measurement=false"
    )
