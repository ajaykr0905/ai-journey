"""Tests that the hedged requests guide states what the sealed report holds."""

from fractions import Fraction
from pathlib import Path

from ai_journey import hedge_cli
from ai_journey.hedge_config import load_config
from ai_journey.matmul_model_traffic import decimal_text
from test_hedge_report import PINNED_SHA256, report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/hedged-requests-lab.md"
CONFIG = load_config(ROOT / "config/hedge.json")
DELAY_HEADER = "| Fleet | Load | Capacity | p50 delay | p90 delay | p95 delay |"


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


def head(row):
    return ["-".join(str(factor) for factor in row["fleet"]), row["load"]]


def test_the_guide_names_the_commands_the_seal_and_the_boundary():
    text = flat(guide())

    assert f"`{hedge_cli.PROG}`" in text
    assert "--config config/hedge.json" in text
    assert f"`{PINNED_SHA256}`" in text
    assert "The lab makes no new measurement, and no server ran for it." in text
    assert "No NVIDIA GPU or vLLM ran for this lab." in text
    for fleet in CONFIG.fleets:
        assert "-".join(str(factor) for factor in fleet) in text
    for mode in CONFIG.modes:
        assert f"`{mode}`" in text


def test_the_delay_table_matches_the_report():
    (found,) = tables(DELAY_HEADER)

    assert found == [
        head(row)
        + [row["capacity"]]
        + [str(item["delay_ns"]) for item in row["delays"]]
        for row in report()["rows"]
    ]


def test_the_delay_facts_match_the_report():
    rows = {(tuple(row["fleet"]), row["load"]): row for row in report()["rows"]}
    for row in report()["rows"]:
        delays = [item["delay_ns"] for item in row["delays"]]
        assert delays == sorted(set(delays))
    for fleet in CONFIG.fleets:
        for delay in range(len(CONFIG.delays)):
            values = [
                rows[(fleet, load)]["delays"][delay]["delay_ns"]
                for load in CONFIG.loads
            ]
            assert values == sorted(set(values))
    equal = CONFIG.fleets[0]
    for load in ("0.5", "0.8"):
        for slow in CONFIG.fleets[1:]:
            for delay in range(len(CONFIG.delays)):
                assert (
                    rows[(slow, load)]["delays"][delay]["delay_ns"]
                    > rows[(equal, load)]["delays"][delay]["delay_ns"]
                )
    p95 = {
        fleet: rows[(fleet, "0.95")]["delays"][-1]["delay_ns"]
        for fleet in CONFIG.fleets
    }
    assert p95[(1, 1, 1, 2)] < p95[equal] and p95[(1, 1, 1, 4)] < p95[equal]
    assert p95[(1, 1, 2, 2)] > p95[equal]


RUN_HEADER = (
    "| Fleet | Load | No hedge | p50 cancel | p50 no-cancel | p90 cancel | "
    "p90 no-cancel | p95 cancel | p95 no-cancel |"
)


def runs(row):
    return [
        next(
            item
            for item in row["hedged"]
            if item["delay"] == delay and item["mode"] == mode
        )
        for delay in CONFIG.delays
        for mode in CONFIG.modes
    ]


def p99(block):
    return block["percentiles"][-1]["sojourn_ns"]


def by(fleet, load):
    (row,) = [
        row
        for row in report()["rows"]
        if tuple(row["fleet"]) == fleet and row["load"] == load
    ]
    return row


def block(row, delay, mode):
    return runs(row)[CONFIG.delays.index(delay) * 2 + CONFIG.modes.index(mode)]


def test_the_sojourn_tables_match_the_report():
    means, tails = tables(RUN_HEADER)[:2]

    assert means == [
        head(row)
        + [row["baseline"]["mean_sojourn_ns"]]
        + [item["mean_sojourn_ns"] for item in runs(row)]
        for row in report()["rows"]
    ]
    assert tails == [
        head(row) + [str(p99(row["baseline"]))] + [str(p99(item)) for item in runs(row)]
        for row in report()["rows"]
    ]


def test_the_sojourn_facts_match_the_report():
    text = flat(guide())
    cuts = {}
    for row in report()["rows"]:
        for delay in CONFIG.delays:
            assert p99(block(row, delay, "cancel")) < p99(row["baseline"])
        cuts[(tuple(row["fleet"]), row["load"])] = p99(
            block(row, "50", "cancel")
        ) / p99(row["baseline"])
    assert min(cuts, key=cuts.get) == ((1, 1, 1, 4), "0.8")
    for fleet, load in (((1, 1, 1, 4), "0.8"), ((1, 1, 1, 1), "0.5")):
        row = by(fleet, load)
        assert (
            f"from {p99(row['baseline'])} ns to {p99(block(row, '50', 'cancel'))} ns"
            in text
        )
    longer = []
    for row in report()["rows"]:
        found = block(row, "50", "cancel")
        if float(found["mean_sojourn_ns"]) > float(row["baseline"]["mean_sojourn_ns"]):
            longer.append((tuple(row["fleet"]), row["load"]))
        assert p99(block(row, "50", "no-cancel")) > p99(row["baseline"])
    assert longer == [
        ((1, 1, 1, 1), "0.95"),
        ((1, 1, 2, 2), "0.8"),
        ((1, 1, 2, 2), "0.95"),
    ]
    row = by((1, 1, 1, 1), "0.8")
    assert (
        f"from {p99(row['baseline'])} ns to {p99(block(row, '50', 'no-cancel'))} ns"
        in text
    )
    same = [
        (tuple(row["fleet"]), row["load"])
        for row in report()["rows"]
        if p99(block(row, "95", "no-cancel")) == p99(row["baseline"])
    ]
    assert same == [((1, 1, 2, 2), "0.95"), ((1, 1, 1, 4), "0.95")]


RATE_HEADER = (
    "| Fleet | Load | p50 cancel | p50 no-cancel | p90 cancel | p90 no-cancel | "
    "p95 cancel | p95 no-cancel |"
)


def test_the_rate_work_and_wait_tables_match_the_report():
    rates, extras = tables(RATE_HEADER)
    (waits,) = tables(RUN_HEADER)[2:]

    assert rates == [
        head(row) + [item["hedge_rate"] for item in runs(row)]
        for row in report()["rows"]
    ]
    assert extras == [
        head(row) + [item["extra_work"] for item in runs(row)]
        for row in report()["rows"]
    ]
    assert waits == [
        head(row)
        + [row["baseline"]["mean_wait_ns"]]
        + [item["mean_wait_ns"] for item in runs(row)]
        for row in report()["rows"]
    ]


def test_the_work_facts_match_the_report():
    text = flat(guide())
    cancel = [
        (Fraction(item["extra_work"]), tuple(row["fleet"]), row["load"], item)
        for row in report()["rows"]
        for item in runs(row)
        if item["mode"] == "cancel"
    ]
    top = max(cancel, key=lambda found: found[0])
    assert top[1:3] == ((1, 1, 1, 1), "0.5") and top[3]["delay"] == "50"
    assert f"at most {top[3]['extra_work']}" in text
    below = [found for found in cancel if found[0] < 0]
    assert len(below) == 6
    assert {found[1] for found in below} == {(1, 1, 2, 2), (1, 1, 1, 4)}
    wide = [block(row, "50", "no-cancel") for row in report()["rows"]]
    rates = sorted(item["hedge_rate"] for item in wide)
    extras = sorted(Fraction(item["extra_work"]) for item in wide)
    assert f"for {rates[0]} to {rates[-1]} of the requests" in text
    assert (
        f"adds {decimal_text(extras[0], 4)} to {decimal_text(extras[-1], 4)} "
        "of extra work" in text
    )
    for row in report()["rows"]:
        if row["load"] != "0.5":
            found = block(row, "50", "no-cancel")
            busy = found["busy_total_ns"]
            assert busy > row["arrival_span_ns"] * Fraction(row["capacity"])
    row = by((1, 1, 1, 1), "0.8")
    assert (
        f"from {row['baseline']['mean_wait_ns']} ns to "
        f"{block(row, '50', 'no-cancel')['mean_wait_ns']} ns" in text
    )
    assert block(row, "90", "cancel")["hedge_rate"] == "0.060"
    assert block(row, "90", "no-cancel")["hedge_rate"] == "0.828"
