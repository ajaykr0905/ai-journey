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
    share = Fraction(found["1.3"]["goodput_per_s"]) / Fraction(
        found["0.9"]["goodput_per_s"]
    )
    assert "about 5% of the goodput at 0.9" in text and round(share * 100) == 5
    assert "about twice the early p99" in text
    for load in ("1.1", "1.2", "1.3"):
        ratio = p99(found[load]["phases"][1]) / p99(found[load]["phases"][0])
        assert 1.75 < ratio < 2.0


LIMIT_HEADER = (
    "| Load | Policy | Limit | Reject rate | Goodput per s | Mean sojourn ms | "
    "p99 sojourn ms | Max sojourn ms |"
)


def limit_rows(policies):
    return [
        [
            row["load"],
            item["policy"],
            str(item["limit"]),
            item["reject_rate"],
            item["goodput_per_s"],
            ms(item["mean_sojourn_ns"]),
            ms(p99(item)),
            ms(item["max_sojourn_ns"]),
        ]
        for row in report()["rows"]
        for item in row["policies"]
        if item["policy"] in policies
    ]


def test_the_bounded_queue_table_matches_the_report():
    assert tables(LIMIT_HEADER)[0] == limit_rows(("bounded-queue",))


def test_the_bounded_queue_claims_hold_in_the_report():
    text = flat(guide())
    longest = report()["service"]["sample_max_ns"]
    found = {
        (row["load"], item["limit"]): item
        for row in report()["rows"]
        for item in row["policies"]
        if item["policy"] == "bounded-queue"
    }
    admit = dict(blocks("admit-all"))

    assert f"`max(S) = {ms(longest)} ms`" in text
    assert all(p99(found[(load, 4)]) < 5_400_000 for load in CONFIG.loads)
    share = Fraction(found[("1.3", 4)]["goodput_per_s"]) / Fraction(
        admit["1.3"]["goodput_per_s"]
    )
    assert "about 23 times the goodput of admit-all" in text and round(share) == 23
    assert "22% of the requests at 1.3" in text
    assert found[("1.3", 4)]["reject_rate"] == "0.2200"
    least = 1 - Fraction(10, 13)
    assert all(
        Fraction(found[("1.3", b)]["reject_rate"]) > least - Fraction(3, 100)
        for b in CONFIG.queue_bounds
    )
    assert "rejects 4% of the requests at 0.7" in text
    assert round(float(found[("0.7", 2)]["reject_rate"]) * 100) == 4
    assert "wait up to 11 ms" in text
    assert round(found[("1.1", 8)]["max_sojourn_ns"] / 1e6) == 11
    assert Fraction(found[("1.3", 8)]["goodput_per_s"]) < Fraction(
        found[("1.3", 4)]["goodput_per_s"]
    )


def test_the_global_and_wait_limit_table_matches_the_report():
    assert tables(LIMIT_HEADER)[1] == limit_rows(("global-limit", "wait-limit"))


def test_the_global_and_wait_limit_claims_hold_in_the_report():
    text = flat(guide())
    rows = {
        row["load"]: {(i["policy"], i["limit"]): i for i in row["policies"]}
        for row in report()["rows"]
    }
    top = rows["1.3"]
    longest = report()["service"]["sample_max_ns"]
    average = Fraction(report()["service"]["sample_mean_ns"])
    bound = CONFIG.slo_ns - average + longest

    assert f"about {float(bound) / 1e6:.2f} ms" in text
    assert "rejects 33% of the requests at 1.3" in text
    assert round(float(top[("global-limit", 8)]["reject_rate"]) * 100) == 33
    assert all(
        top[("global-limit", 8)]["reject_rate"]
        > top[("bounded-queue", b)]["reject_rate"]
        for b in CONFIG.queue_bounds
    )
    assert f"Its p99 at 1.3 is {ms(p99(top[('global-limit', 16)]))} ms" in text
    assert p99(top[("global-limit", 16)]) > 2 * CONFIG.slo_ns
    wait = top[("wait-limit", CONFIG.slo_ns)]
    assert all(
        row[("wait-limit", CONFIG.slo_ns)]["max_sojourn_ns"] < 5_750_000
        for row in rows.values()
    )
    assert (
        f"rejects 21% of the requests and gets a goodput of {wait['goodput_per_s']}"
        in text
    )
    best = max(top.values(), key=lambda item: Fraction(item["goodput_per_s"]))
    assert (best["policy"], best["limit"]) == ("bounded-queue", 4)
    assert f"at 1.3, {best['goodput_per_s']} per second" in text


def test_the_guide_states_what_the_model_leaves_out():
    text = flat(guide())

    assert "A rejected request gets no retry." in text
    assert "A real test needs a server fleet" in text
