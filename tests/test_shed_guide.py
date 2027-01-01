"""Tests that the load shedding guide states what the sealed report holds."""

from fractions import Fraction
from pathlib import Path

from ai_journey.shed_config import load_config
from test_shed_report import report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/load-shedding-lab.md"
CONFIG = load_config(ROOT / "config/shed.json")
ADMIT_HEADER = (
    "| Load | Reject rate | Goodput per s | Mean sojourn ms | p99 sojourn ms | "
    "Early p99 ms | Late p99 ms |"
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


def ms(value):
    return f"{float(value) / 1e6:.2f}"


def p99(block):
    return block["percentiles"][-1]["sojourn_ns"]


def blocks(policy):
    return [
        (row["load"], item)
        for row in report()["rows"]
        for item in row["policies"]
        if item["policy"] == policy
    ]


def test_the_guide_is_ascii_and_names_the_commands():
    text = guide()

    assert text.isascii()
    assert "python -m ai_journey.shed_cli report" in text
    assert "--config config/shed.json" in text
    assert "`ai-journey-shed`" in text
    assert "The lab makes no new measurement, and no server ran for it." in flat(text)


def test_the_guide_gives_the_steps_of_the_pinned_config():
    text = flat(guide())

    assert f"Each of {CONFIG.requests} requests" in text
    assert f"offered loads from {CONFIG.loads[0]} to {CONFIG.loads[-1]}" in text
    assert "the bounds 2, 4 and 8" in text and "a global limit of 8 and 16" in text
    assert f"SLO of {CONFIG.slo_ns // 10**6} ms" in text
    assert "`p = rho * n * slot_ns / mean(S)`" in text


def test_the_admit_all_table_matches_the_report():
    (table,) = tables(ADMIT_HEADER)

    assert table == [
        [
            load,
            item["reject_rate"],
            item["goodput_per_s"],
            ms(item["mean_sojourn_ns"]),
            ms(p99(item)),
            ms(p99(item["phases"][0])),
            ms(p99(item["phases"][1])),
        ]
        for load, item in blocks("admit-all")
    ]


def test_the_collapse_claims_hold_in_the_report():
    found = dict(blocks("admit-all"))
    text = flat(guide())

    assert "more than 20 times the SLO" in text
    assert p99(found["1.3"]) > 20 * CONFIG.slo_ns
    share = Fraction(found["1.3"]["goodput_per_s"]) / Fraction(found["0.9"]["goodput_per_s"])
    assert "about 5% of the goodput at 0.9" in text and round(share * 100) == 5
    assert "about twice the early p99" in text
    for load in ("1.1", "1.2", "1.3"):
        ratio = p99(found[load]["phases"][1]) / p99(found[load]["phases"][0])
        assert 1.75 < ratio < 2.0
