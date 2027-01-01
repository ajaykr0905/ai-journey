"""Tests that the speed drift guide states what the sealed report holds."""

import shlex
from fractions import Fraction
from pathlib import Path

from ai_journey import drift_cli
from ai_journey.drift_config import load_config
from ai_journey.drift_report import EVIDENCE_BOUNDARY, LEARNED, REFERENCE, summary_lines
from ai_journey.matmul_model_traffic import decimal_text
from test_drift_report import report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/speed-drift-lab.md"
PATH = ROOT / "config/drift.json"
CONFIG = load_config(PATH)
REFERENCE_HEADER = (
    "| Scenario | Load | Stale weighted round-robin | Shortest queue | Stale "
    "expected delay | Current expected delay |"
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


def rows(scenario=None):
    return [
        row
        for row in report()["rows"]
        if scenario is None or row["scenario"] == scenario
    ]


def by_name(blocks):
    return {item["policy"]: item for item in blocks}


def phase(item, name):
    return item["phases"][0 if name == "before" else 1]


def wait(item, name):
    return Fraction(phase(item, name)["mean_wait_ns"])


def p99(item, name="after"):
    return phase(item, name)["percentiles"][-1]["sojourn_ns"]


def head(row):
    return [row["scenario"], row["load"]]


def ratios(name, scenarios):
    found = []
    for scenario in scenarios:
        for row in rows(scenario):
            reference = by_name(row["reference"])
            found.append(
                wait(reference[name], "after")
                / wait(reference["current-expected-delay"], "after")
            )
    return [decimal_text(min(found), 2), decimal_text(max(found), 2)]


def test_the_reference_tables_match_the_report():
    before, after, tails = tables(REFERENCE_HEADER)

    assert before == [
        head(row) + [phase(item, "before")["mean_wait_ns"] for item in row["reference"]]
        for row in rows()
    ]
    assert after == [
        head(row) + [phase(item, "after")["mean_wait_ns"] for item in row["reference"]]
        for row in rows()
    ]
    assert tails == [
        head(row) + [str(p99(item)) for item in row["reference"]] for row in rows()
    ]
    assert [item["policy"] for item in rows()[0]["reference"]] == list(REFERENCE)


def test_the_reference_facts_match_the_report():
    text = flat(guide())
    for one, other in zip(rows("recovery"), rows("move")):
        for left, right in zip(one["reference"], other["reference"]):
            assert wait(left, "before") == wait(right, "before")
            assert phase(left, "before")["waited"] == phase(right, "before")["waited"]
        sojourns = [
            [phase(item, "before")["mean_sojourn_ns"] for item in row["reference"]]
            for row in (one, other)
        ]
        assert (sojourns[0] == sojourns[1]) == (one["load"] == "0.5")
    for row in rows("slow-down"):
        found = by_name(row["reference"])
        stale = dict(found["stale-expected-delay"], policy="shortest-queue")
        assert stale == found["shortest-queue"]
        queue, current = found["shortest-queue"], found["current-expected-delay"]
        assert wait(queue, "after") < wait(current, "after")
        assert p99(queue) > p99(current)
    for row in rows("slow-down") + rows("move"):
        found = by_name(row["reference"])
        assert p99(found["current-expected-delay"]) < p99(found["shortest-queue"])
    for row in rows("recovery"):
        found = by_name(row["reference"])
        assert p99(found["current-expected-delay"]) == p99(found["shortest-queue"])
    assert ratios("stale-weighted-round-robin", ("slow-down", "move")) == [
        "13.17",
        "275.38",
    ]
    assert ratios("stale-expected-delay", ("recovery",)) == ["2.88", "4.43"]
    assert ratios("stale-expected-delay", ("move",)) == ["2.38", "5.27"]
    for sentence in (
        "Before the change, the reference policies of `recovery` and `move` have "
        "the same mean waits.",
        "At the loads 0.8 and 0.95, some requests arrive before the change and "
        "start after it at replica 0.",
        "In each `slow-down` row, stale expected delay has the numbers of "
        "shortest queue.",
        "After the change, stale weighted round-robin waits 13.17 to 275.38 "
        "times as long as current expected delay in the 6 rows of `slow-down` "
        "and `move`.",
        "After the change, stale expected delay waits 2.88 to 4.43 times as long "
        "as current expected delay in the 3 `recovery` rows. In the 3 `move` "
        "rows, the range is 2.38 to 5.27.",
        "In the 3 `slow-down` rows, shortest queue has a shorter mean wait after "
        "the change than current expected delay, but a higher p99.",
        "After the change, current expected delay has a lower p99 than shortest "
        "queue in each of the 6 rows of `slow-down` and `move`. In the 3 "
        "`recovery` rows, the two p99 values are the same.",
    ):
        assert sentence in text, sentence


def test_the_service_facts_match_the_report():
    service = report()["service"]

    assert (
        f"The 24 samples have a mean of {service['sample_mean_ns']} ns, and the "
        f"1000 drawn service times have a mean of {service['drawn_mean_ns']} ns."
        in flat(guide())
    )


def test_the_steps_name_each_scenario_and_the_change_request():
    text = flat(guide())

    assert CONFIG.change_request == 500 and CONFIG.requests == 1000
    assert "at the arrival of request 500 of 1000" in text
    for scenario in CONFIG.scenarios:
        before = "-".join(str(factor) for factor in scenario.before)
        after = "-".join(str(factor) for factor in scenario.after)
        assert f"In `{scenario.name}`, the fleet {before} becomes {after}" in text
    assert "Each scenario here has the capacity 13/4." in text
    assert {scenario.capacity for scenario in CONFIG.scenarios} == {Fraction(13, 4)}


def test_the_guide_states_the_lines_that_the_commands_print():
    lines = summary_lines(report())
    kinds = [line.split()[0] for line in lines]
    text = flat(guide())

    assert kinds.count("reference") == 9
    assert kinds.count("learned") == 9 * len(CONFIG.alphas)
    assert kinds[-1].startswith("drift=")
    assert (
        "it prints one reference line with the mean wait after the change of "
        "each reference policy." in text
    )
    assert "Then it prints one learned line for each alpha" in text
    assert "Then it prints the seal last." in text
    assert (
        "A pass prints one line with the seal and the counts of rows, requests, "
        "alphas and policies." in text
    )


def test_the_rules_section_gives_each_rule_and_policy():
    rules = flat(guide().split("\n## Rules\n", 1)[1].split("\n## ", 1)[0])

    assert set(report()["rules"]) == {
        "arrivals",
        "service",
        "fleet",
        "scenario",
        "drift",
        "reference",
        "response",
        "estimate",
        "learned",
        "phase",
        "percentile",
    }
    for label in (
        "- Arrivals, service and percentiles:",
        "- Change:",
        "- Load:",
        "- Phases:",
        "- Response and estimate:",
    ):
        assert label in rules, label
    for policy in REFERENCE + LEARNED:
        assert f"- `{policy}`:" in rules, policy
    assert f"`P = {CONFIG.probe_every}`" in rules
    assert "`i mod P = P - 1`" in rules
    assert "`start[i] < T`" in rules
    assert "`e[r] = e[r] + round(alpha * (v - e[r]))`" in rules
    assert "`max(1, round(10**6 * min(e) / e[r]))`" in rules
    assert "`finish[j] <= a[i]`" in rules


def test_the_commands_parse_and_name_real_files():
    text = guide()
    block = text.split("```bash\n", 1)[1].split("```", 1)[0]
    commands = [shlex.split(line) for line in block.replace("\\\n", " ").splitlines()]

    assert len(commands) == 2
    for argv in commands:
        assert argv[:4] == ["PYTHONPATH=src", "python", "-m", "ai_journey.drift_cli"]
        args = drift_cli.build_parser().parse_args(argv[4:])
        assert (ROOT / args.config).resolve() == PATH
    assert f"`{drift_cli.PROG}`" in text


def test_the_guide_names_the_seal_and_the_boundary():
    text = flat(guide())

    assert f"`{report()['report_sha256']}`" in text
    for key, value in EVIDENCE_BOUNDARY.items():
        if type(value) is bool:
            assert f"`{key}`" in text, key
    assert "`new_measurement` and `server_ran` are false." in text


def test_the_guide_is_ascii():
    assert guide().isascii()
