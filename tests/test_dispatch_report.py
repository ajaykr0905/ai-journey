"""Tests of the sealed report of the replica dispatch lab."""

from fractions import Fraction
from functools import cache
from pathlib import Path

from ai_journey.arrivals_draws import arrival_times
from ai_journey.dispatch_config import load_config
from ai_journey.dispatch_replicas import POLICIES, POLICY_RULES, run_dispatch
from ai_journey.dispatch_report import (
    EVIDENCE_BOUNDARY,
    KIND,
    build_report,
    sealed_report,
    summary_lines,
)
from ai_journey.dispatch_services import service_times
from ai_journey.dispatch_stale import STALE_POLICIES, run_stale
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.memory_access_report import report_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/dispatch.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
PINNED_SHA256 = "684d8b7576bf1f8f4a32adbddf72ba78a03a99695167b65c96dedf59da759cf2"


@cache
def report():
    return sealed_report(CONFIG, SOURCE)


def rows():
    return {(row["replicas"], row["load"]): row for row in report()["rows"]}


def policies(row):
    return {item["policy"]: item for item in row["policies"]}


def test_the_report_is_sealed_with_the_pinned_seal():
    found = report()

    assert found["kind"] == KIND
    assert found["report_sha256"] == PINNED_SHA256
    assert found["report_sha256"] == report_digest(found)
    assert found["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert found["evidence_boundary"]["new_measurement"] is False
    assert found["rules"]["policies"] == POLICY_RULES
    assert build_report(CONFIG, SOURCE) == {
        key: value for key, value in found.items() if key != "report_sha256"
    }


def test_the_rows_cover_each_replica_count_and_each_load_in_order():
    assert list(rows()) == [
        (replicas, load) for replicas in (1, 2, 4, 8) for load in ("0.5", "0.8", "0.95")
    ]
    for row in report()["rows"]:
        assert [item["policy"] for item in row["policies"]] == list(POLICIES)
        assert Fraction(row["offered_erlangs"]) == row["replicas"] * Fraction(
            row["load"]
        )


def test_one_replica_gives_one_queue_for_every_policy():
    for load in CONFIG.loads:
        row = rows()[(1, load)]
        central = row["central"]
        model = row["model"]
        for item in row["policies"]:
            assert item["mean_wait_ns"] == central["mean_wait_ns"]
            assert item["percentiles"] == central["percentiles"]
            assert item["requests_per_replica"] == [1000]
        assert model["split_mean_wait_ns"] == model["central_mean_wait_ns"]
        assert model["erlang_c"] == decimal_text(Fraction(load), 6)


def test_least_work_gives_the_central_queue_in_every_row():
    for row in report()["rows"]:
        least = policies(row)["least-work"]
        assert row["least_work_matches_central"] is True
        assert least["mean_wait_ns"] == row["central"]["mean_wait_ns"]
        assert least["percentiles"] == row["central"]["percentiles"]


def test_a_row_states_its_runs():
    row = rows()[(4, "0.8")]
    p = Fraction(row["slot_probability"])
    arrivals = arrival_times(CONFIG.seed, CONFIG.requests, CONFIG.slot_ns, p)
    services = service_times(CONFIG, SOURCE)
    for item in row["policies"]:
        run = run_dispatch(arrivals, services, 4, item["policy"], seed=CONFIG.seed)
        assert item["requests_per_replica"] == list(run.per_replica)
        assert item["waited"] == sum(1 for wait in run.waits if wait)
        assert item["max_in_replica"] == max(run.in_replica) + 1
        assert Fraction(item["mean_wait_ns"]) == round(
            Fraction(sum(run.waits), 1000), 1
        )
    assert row["arrival_span_ns"] == arrivals[-1] - arrivals[0]


def test_random_dispatch_keeps_the_one_server_wait_and_pooling_cuts_it():
    for load in CONFIG.loads:
        split = {rows()[(n, load)]["model"]["split_mean_wait_ns"] for n in (1, 2, 4, 8)}
        assert len(split) == 1
        central = [
            Fraction(rows()[(n, load)]["model"]["central_mean_wait_ns"])
            for n in (1, 2, 4, 8)
        ]
        assert central == sorted(central, reverse=True)
        waits = [
            Fraction(rows()[(n, load)]["central"]["mean_wait_ns"]) for n in (2, 4, 8)
        ]
        assert waits == sorted(waits, reverse=True)
    for replicas in (2, 4, 8):
        for load in CONFIG.loads:
            found = policies(rows()[(replicas, load)])
            mean = {
                name: Fraction(item["mean_wait_ns"]) for name, item in found.items()
            }
            # The random split waits the most and the least-work policy the least.
            assert max(mean, key=mean.get) == "random"
            assert min(mean, key=mean.get) == "least-work"


def test_the_service_block_gives_the_drawn_and_recorded_means():
    service = report()["service"]

    assert service["samples"] == 24
    assert service["sample_mean_ns"] == "992399.3"
    assert service["drawn_mean_ns"] == "990435.5"
    assert [item["service_ns"] for item in service["percentiles"]] == [
        1098666,
        1579459,
        1746167,
    ]


def test_the_summary_gives_two_lines_for_each_row_and_the_seal_last():
    lines = summary_lines(report())

    # Two lines for each of 12 rows, one stale line for each of 3 periods of
    # the 9 rows with two or more replicas, and the seal.
    assert len(lines) == 2 * 12 + 9 * 3 + 1
    assert lines[-2] == (
        "stale replicas=8 load=0.95 refresh_ns=10000000 mean_wait_ns "
        "stale-shortest-queue=34132721.2 stale-two-choices=4196881.4 "
        "stale-least-work=34132721.2 counted-shortest-queue=1501089.4 "
        "counted-two-choices=2307517.0 largest_herd=102/28/102/14/14"
    )
    assert lines[14] == (
        "dispatch replicas=4 load=0.8 mean_wait_ns random=1966968.4 "
        "round-robin=621122.6 shortest-queue=542093.9 two-choices=730245.7 "
        "least-work=439701.5 central=439701.5 split_model=2329449.4 "
        "central_model=434174.8"
    )
    assert lines[15] == (
        "tail replicas=4 load=0.8 p99 sojourn_ns random=11189876 "
        "round-robin=5377123 shortest-queue=4542541 two-choices=5005249 "
        "least-work=4101624 central=4101624"
    )
    assert lines[-1] == (
        f"dispatch={PINNED_SHA256} rows=12 requests=1000 policies=5 "
        "least_work_matches_central=12 new_measurement=false"
    )


def test_each_row_with_two_or_more_replicas_has_a_stale_block():
    for (replicas, _), row in rows().items():
        if replicas == 1:
            assert row["stale"] == []
            continue
        assert [block["refresh_ns"] for block in row["stale"]] == list(
            CONFIG.refresh_ns
        )
        for block in row["stale"]:
            assert [item["policy"] for item in block["policies"]] == list(
                STALE_POLICIES
            )
    assert CONFIG.refresh_ns == (100000, 1000000, 10000000)


def test_a_stale_block_states_its_runs():
    row = rows()[(8, "0.8")]
    p = Fraction(row["slot_probability"])
    arrivals = arrival_times(CONFIG.seed, CONFIG.requests, CONFIG.slot_ns, p)
    services = service_times(CONFIG, SOURCE)
    block = row["stale"][-1]
    for item in block["policies"]:
        stale = run_stale(
            arrivals, services, 8, item["policy"], 10000000, seed=CONFIG.seed
        )
        assert item["largest_herd"] == stale.largest_herd
        assert item["max_in_replica"] == max(stale.run.in_replica) + 1
        assert item["waited"] == sum(1 for wait in stale.run.waits if wait)


def test_a_10_ms_board_herds_and_counting_the_own_sends_stops_it():
    for (replicas, load), row in rows().items():
        if replicas == 1:
            continue
        random = Fraction(policies(row)["random"]["mean_wait_ns"])
        slowest = {item["policy"]: item for item in row["stale"][-1]["policies"]}
        herded = slowest["stale-shortest-queue"]
        counted = slowest["counted-shortest-queue"]
        # The stale shortest queue waits longer than a random split, and the
        # counted one waits less.
        assert Fraction(herded["mean_wait_ns"]) > random, (replicas, load)
        assert Fraction(counted["mean_wait_ns"]) < random, (replicas, load)
        assert counted["largest_herd"] < herded["largest_herd"]
