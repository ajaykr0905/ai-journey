"""Tests that the autoscaling guide states what the sealed report holds."""

from fractions import Fraction
from pathlib import Path

from ai_journey import scale_cli
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.scale_report import EVIDENCE_BOUNDARY
from test_scale_report import PINNED_SHA256, report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/autoscaling-lab.md"
STATIC_HEADER = (
    "| Fleet | Replicas | Mean sojourn | p99 sojourn | p99 after the step up "
    "| Replica-seconds |"
)
STEP_HEADER = "| Fleet | Step | Offered | Requests | Mean sojourn | p99 sojourn |"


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


def p99(block):
    return block["percentiles"][-1]["sojourn_ns"]


def ratio(top, bottom):
    return decimal_text(Fraction(top, bottom), 2)


def static_rows():
    return [row for row in report()["rows"] if row["kind"] == "static"]


def test_the_guide_is_ascii_and_names_the_commands_and_the_seal():
    text = guide()

    assert text.isascii()
    assert "python -m ai_journey.scale_cli report" in text
    assert "python -m ai_journey.scale_cli verify" in text
    assert f"`{scale_cli.PROG}`" in text
    assert f"`{PINNED_SHA256}`" in text
    assert "The exit code is 0 for a pass and 1" in flat(text)


def test_the_guide_states_the_model_boundary():
    text = flat(guide())

    assert EVIDENCE_BOUNDARY["new_measurement"] is False
    assert "The lab makes no new measurement, and no server ran for it." in text
    assert "No NVIDIA GPU, vLLM or Kubernetes ran for this lab." in text


def test_the_setup_numbers_match_the_report():
    found = report()
    text = flat(guide())
    service = found["service"]

    assert f"This gives {found['load']['requests']} requests." in text
    assert f"near the mean load of {found['load']['mean_offered']}" in text
    assert (
        f"The 24 samples have a mean of {service['sample_mean_ns']} ns, and the "
        f"{found['load']['requests']} drawn service times have a mean of "
        f"{service['drawn_mean_ns']} ns."
    ) in text
    assert (
        f"The p99 of the drawn service times is "
        f"{service['percentiles'][-1]['service_ns']} ns."
    ) in text


def test_the_static_tables_match_the_report():
    (summary,), (steps,) = tables(STATIC_HEADER), tables(STEP_HEADER)

    assert summary == [
        [
            row["fleet"],
            str(row["initial_replicas"]),
            row["mean_sojourn_ns"],
            str(p99(row)),
            str(p99(row["window"])),
            row["replica_seconds"],
        ]
        for row in static_rows()
    ]
    assert steps == [
        [
            row["fleet"],
            str(step["step"]),
            step["offered"],
            str(step["requests"]),
            step["mean_sojourn_ns"],
            str(p99(step)),
        ]
        for row in static_rows()
        for step in row["steps"]
    ]


def test_the_static_facts_match_the_report():
    mean, peak = static_rows()
    text = flat(guide())

    assert ratio(p99(mean), p99(peak)) == "120.68"
    assert ratio(peak["replica_ns"], mean["replica_ns"]) == "1.99"
    assert p99(mean["steps"][2]) > p99(mean["steps"][1])
    for sentence in (
        "Its p99 sojourn time is 120.68 times the p99 of the fleet for the peak.",
        "The fleet for the peak costs 1.99 times the replica-seconds of the fleet "
        "for the mean.",
        "the requests of step 2 wait behind the requests of step 1.",
    ):
        assert sentence in text, sentence


AUTOSCALER_HEADER = (
    "| Autoscaler | Warm-up | Mean sojourn | p99 sojourn | p99 after the step up "
    "| Replica-seconds | Scale ups | Scale downs | Most replicas |"
)
MS = 10**6


def scaled_rows():
    return [row for row in report()["rows"] if row["kind"] == "autoscaler"]


def scaled(name, warmup_ms):
    (row,) = [
        row
        for row in scaled_rows()
        if row["fleet"] == name and row["warmup_ns"] == warmup_ms * MS
    ]
    return row


def percent(top, bottom):
    return decimal_text(Fraction(100 * top, bottom), 1)


def test_the_autoscaler_table_matches_the_report():
    (found,) = tables(AUTOSCALER_HEADER)

    assert found == [
        [
            row["fleet"],
            str(row["warmup_ns"] // MS),
            row["mean_sojourn_ns"],
            str(p99(row)),
            str(p99(row["window"])),
            row["replica_seconds"],
            str(row["scale_ups"]),
            str(row["scale_downs"]),
            str(row["max_provisioned"]),
        ]
        for row in scaled_rows()
    ]


def test_the_thresholds_in_the_guide_match_the_config():
    text = flat(guide())

    for item in report()["config"]["autoscalers"]:
        assert (
            f"`{item['name']}` adds a replica when the {item['signal']} signal is "
            f"above {item['up']} and removes one when it is below {item['down']}."
        ) in text


def test_the_autoscaler_facts_match_the_report():
    mean, peak = static_rows()
    shares = [percent(row["replica_ns"], peak["replica_ns"]) for row in scaled_rows()]
    shares = sorted(shares, key=Fraction)
    busy, queue3 = scaled("busy-90", 0), scaled("queue-3", 0)
    ups = [row["scale_ups"] for row in scaled_rows()]
    text = flat(guide())

    assert all(row["replica_ns"] < peak["replica_ns"] for row in scaled_rows())
    assert [shares[0], shares[-1]] == ["53.3", "82.2"]
    assert ratio(p99(busy), p99(peak)) == "1.31"
    assert percent(busy["replica_ns"], peak["replica_ns"]) == "71.1"
    assert ratio(p99(mean), p99(queue3)) == "8.37"
    assert ratio(p99(queue3), p99(scaled("queue-1", 0))) == "5.60"
    assert [min(ups), max(ups)] == [12, 26]
    for row in scaled_rows():
        early = [e for e in row["events"] if e[0] < report()["load"]["step_up_ns"]]
        assert {move for _, move, _ in early} == {1, -1}
    for sentence in (
        "from 53.3 to 82.2 percent of its replica-seconds.",
        "With no warm-up, `busy-90` has a p99 of 1.31 times the p99 of the fleet "
        "for the peak, for 71.1 percent of its replica-seconds.",
        f"With no warm-up, `queue-3` costs {queue3['replica_seconds']} "
        f"replica-seconds, near the {mean['replica_seconds']} of the fleet for "
        "the mean. Its p99 is 8.37 times lower",
        "With no warm-up, its p99 is 5.60 times the p99 of `queue-1`.",
        "from 12 to 26 scale ups.",
    ):
        assert sentence in text, sentence
