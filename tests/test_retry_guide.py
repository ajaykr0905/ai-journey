"""Tests that the retry storms guide states what the sealed report holds."""

from fractions import Fraction
from pathlib import Path

from ai_journey import retry_cli
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.retry_config import load_config
from ai_journey.retry_policies import POLICIES
from ai_journey.retry_report import EVIDENCE_BOUNDARY
from test_retry_report import report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/retry-storms-lab.md"
CONFIG = load_config(ROOT / "config/retry.json")
WHOLE_HEADER = (
    "| Load | Policy | Attempts | Amplification | Success rate | First-try "
    "successes | Wasted work ns | Wasted share | Recovery ns |"
)


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def tables(header):
    """Each table under ``header``, as lists of cells."""

    lines = guide().splitlines()
    found = []
    for start in [index for index, line in enumerate(lines) if line == header]:
        rows = []
        for line in lines[start + 2 :]:
            if not line.startswith("|"):
                break
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
        found.append(rows)
    return found


def policies(load):
    (row,) = [row for row in report()["rows"] if row["load"] == load]
    return {item["policy"]: item for item in row["policies"]}


def recovery(value):
    return "none" if value is None else str(value)


def ms(value):
    return decimal_text(Fraction(value, 10**6), 2)


def test_the_guide_is_ascii_and_states_the_evidence_boundary():
    text = guide()

    assert text.isascii()
    assert "The lab makes no new measurement, and no server ran for it." in text
    assert EVIDENCE_BOUNDARY["new_measurement"] is False
    assert f"`{retry_cli.PROG}`" in text
    for name in POLICIES:
        assert f"- `{name}`:" in text, name


def test_the_guide_states_the_config():
    text = flat(guide())
    start, end, copies = CONFIG.pulse.start, CONFIG.pulse.end, CONFIG.pulse.copies

    assert f"draws {CONFIG.requests} open-loop arrivals" in text
    assert f"fleet of {CONFIG.replicas} equal replicas" in text
    assert f"arrivals {start} to {end - 1} brings {copies} requests" in text
    assert f"`{start} <= k < {end}`" in text
    assert f"`tau = {CONFIG.timeout_ns // 10**6} ms`" in text
    assert f"up to {CONFIG.max_retries} retries" in text
    assert f"`retries + 1 <= {CONFIG.budget_ratio} * first_tries`" in text
    assert f"from which {CONFIG.recovery_run} requests in a row" in text
    service = report()["service"]
    assert f"mean of {service['sample_mean_ns']} ns" in text
    assert f"mean of {service['drawn_mean_ns']} ns" in text
    assert f"is {service['percentiles'][-1]['service_ns']} ns" in text


def test_the_whole_run_table_matches_the_report():
    (found,) = tables(WHOLE_HEADER)

    assert found == [
        [
            row["load"],
            item["policy"],
            str(item["attempts"]),
            item["amplification"],
            item["success_rate"],
            str(item["first_try_successes"]),
            str(item["wasted_ns"]),
            item["wasted_share"],
            recovery(item["recovery_ns"]),
        ]
        for row in report()["rows"]
        for item in row["policies"]
    ]


def test_the_whole_run_facts_match_the_report():
    text = flat(guide())
    rows = report()["rows"]
    loads = CONFIG.loads
    none = [policies(load)["no-retry"] for load in loads]
    quick = [policies(load)["immediate"] for load in loads]
    budget = [policies(load)["budget"] for load in loads]

    assert [row["pulse_load"] for row in rows] == ["1.100", "2.500", "3.500"]
    assert [row["retry_load"] for row in rows] == ["0.880", "2.000", "2.800"]
    assert [ms(item["recovery_ns"]) for item in none] == ["14.43", "68.43", "156.83"]
    assert [item["amplification"] for item in quick] == ["2.280", "3.025", "3.038"]
    assert [item["recovery_ns"] for item in quick[1:]] == [None, None]
    assert ms(quick[0]["recovery_ns"]) == "1311.39"
    ratio = Fraction(quick[0]["recovery_ns"], none[0]["recovery_ns"])
    assert decimal_text(ratio, 2) == "90.88"
    for load in loads[1:]:
        found = policies(load)
        same = dict(found["backoff"], policy="immediate")
        assert same == found["immediate"]
    assert ms(policies("0.22")["backoff"]["recovery_ns"]) == "1277.57"
    assert [item["amplification"] for item in budget] == ["1.042", "1.049", "1.070"]
    assert [ms(item["recovery_ns"]) for item in budget] == [
        "65.32",
        "144.30",
        "342.97",
    ]
    assert [quick[0]["wasted_share"], quick[2]["wasted_share"]] == ["0.7447", "0.8941"]
    assert [budget[0]["wasted_share"], budget[2]["wasted_share"]] == [
        "0.1315",
        "0.4132",
    ]
    for load in loads:
        found = policies(load)
        best = Fraction(found["no-retry"]["success_rate"])
        assert all(Fraction(item["success_rate"]) <= best for item in found.values())
    for sentence in (
        "The pulse load is 1.1, 2.5 and 3.5 at the 3 base loads. If each request "
        "sends `k + 1 = 4` attempts, the load is 0.88, 2.0 and 2.8.",
        "No retry has the amplification 1.000 at each load, and the fleet "
        "recovers 14.43 ms, 68.43 ms and 156.83 ms after the pulse.",
        "Immediate retry has the amplification 2.280, 3.025 and 3.038.",
        "At 0.22 it recovers after 1311.39 ms, 90.88 times as long as with no "
        "retry.",
        "Backoff has the numbers of immediate retry at the base loads 0.5 and "
        "0.7. At 0.22 it recovers after 1277.57 ms.",
        "The budget has the amplification 1.042, 1.049 and 1.070, below 1.1 at "
        "each load. The fleet recovers after 65.32 ms, 144.30 ms and 342.97 ms.",
        "The wasted share of immediate retry is 0.7447 to 0.8941. For the budget "
        "it is 0.1315 to 0.4132.",
        "No policy has a higher success rate than no retry in any row.",
    ):
        assert sentence in text, sentence


PHASE_HEADER = (
    "| Load | Policy | Phase | Attempts | Amplification | Success rate | "
    "Wasted share |"
)


def part(item, name):
    (found,) = [block for block in item["phases"] if block["phase"] == name]
    return found


def test_the_phase_table_matches_the_report():
    (found,) = tables(PHASE_HEADER)

    assert found == [
        [
            row["load"],
            item["policy"],
            block["phase"],
            str(block["attempts"]),
            block["amplification"],
            block["success_rate"],
            block["wasted_share"],
        ]
        for row in report()["rows"]
        for item in row["policies"]
        for block in item["phases"][1:]
    ]


def test_the_phase_facts_match_the_report():
    text = flat(guide())
    for load in CONFIG.loads:
        found = policies(load)
        assert part(found["no-retry"], "pulse")["requests"] == 300
        assert part(found["no-retry"], "after")["requests"] == 1940
        for item in found.values():
            before, pulse = part(item, "before"), part(item, "pulse")
            assert before["retries"] == 0 and before["success_rate"] == "1.0000"
            assert pulse["successes"] == pulse["first_try_successes"]
            assert Fraction(pulse["success_rate"]) <= Fraction(
                part(found["no-retry"], "pulse")["success_rate"]
            )
    for load in ("0.5", "0.7"):
        for name in ("immediate", "backoff"):
            after = part(policies(load)[name], "after")
            assert after["attempts"] == 4 * 1940 and after["successes"] == 0
            assert after["wasted_share"] == "1.0000"
    budget = [part(policies(load)["budget"], "after") for load in CONFIG.loads]
    none = [part(policies(load)["no-retry"], "after") for load in CONFIG.loads]
    assert [item["amplification"] for item in budget] == ["1.003", "1.015", "1.049"]
    assert [item["success_rate"] for item in budget] == ["0.9691", "0.8613", "0.5119"]
    assert [item["success_rate"] for item in none] == ["0.9902", "0.9325", "0.7784"]
    for sentence in (
        "Before the pulse, no policy sends a retry at any load, and each request "
        "succeeds.",
        "Each success in the pulse is a first try: no retry of a pulse request "
        "succeeds, at any load and with any policy.",
        "But with immediate retry or backoff, each of the 1940 requests sends 4 "
        "attempts, no request succeeds, and the wasted share is 1.0000. This is "
        "the metastable state: the retries alone keep the fleet overloaded.",
        "After the pulse, the budget has the amplification 1.003, 1.015 and "
        "1.049, and the success rate 0.9691, 0.8613 and 0.5119. No retry has the "
        "success rate 0.9902, 0.9325 and 0.7784.",
    ):
        assert sentence in text, sentence


LATENCY_HEADER = "| Load | Policy | p50 ns | p90 ns | p99 ns |"


def cell(value):
    return "none" if value is None else str(value)


def test_the_latency_table_matches_the_report():
    (found,) = tables(LATENCY_HEADER)

    assert [item for item in CONFIG.percentiles] == ["50", "90", "99"]
    assert found == [
        [row["load"], item["policy"]]
        + [cell(entry["latency_ns"]) for entry in part(item, "after")["latency_ns"]]
        for row in report()["rows"]
        for item in row["policies"]
    ]


def test_the_latency_facts_and_the_limits_match_the_report():
    text = flat(guide())
    found = {
        name: part(item, "after")["latency_ns"][-1]["latency_ns"]
        for name, item in policies("0.22").items()
    }

    assert found == {
        "no-retry": 2098168,
        "immediate": 30101093,
        "backoff": 62838830,
        "budget": 2098168,
    }
    assert found["immediate"] > CONFIG.timeout_ns
    for load in ("0.5", "0.7"):
        for name in ("immediate", "backoff"):
            values = part(policies(load)[name], "after")["latency_ns"]
            assert all(entry["latency_ns"] is None for entry in values)
    assert EVIDENCE_BOUNDARY["server_ran"] is False
    for sentence in (
        "At the base load 0.22, the p99 after the pulse is 2098168 ns with no "
        "retry and with the budget. It is 30101093 ns with immediate retry and "
        "62838830 ns with backoff. Some requests succeed only on a retry.",
        "At the base loads 0.5 and 0.7, immediate retry and backoff have no "
        "latency after the pulse, because no request succeeds.",
        "The replicas have no cancel.",
        "The service times are 24 recorded values from one Apple host.",
        "A real test needs a fleet of servers that runs the recorded service.",
    ):
        assert sentence in text, sentence
