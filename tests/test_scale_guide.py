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
