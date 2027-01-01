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
LEARNED_HEADER = (
    "| Scenario | Load | Alpha | Learned expected delay | Learned weighted "
    "round-robin | Peak EWMA | Probed expected delay |"
)
LED, LWRR, PEAK, PROBED = LEARNED
STALE_HEADER = (
    "| Load | Alpha | Estimate at the change | Estimate at the end | Requests "
    "after the change | Requests with the probe |"
)
BALANCE_HEADER = "| Alpha | Policy | Mean wait after | Requests per replica after |"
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


def learned(row, alpha):
    (block,) = [item for item in row["learned"] if item["alpha"] == alpha]
    return by_name(block["policies"])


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


def test_the_learned_tables_match_the_report():
    before, after, tails = tables(LEARNED_HEADER)

    for found, value in (
        (before, lambda item: phase(item, "before")["mean_wait_ns"]),
        (after, lambda item: phase(item, "after")["mean_wait_ns"]),
        (tails, lambda item: str(p99(item))),
    ):
        assert found == [
            head(row) + [block["alpha"]] + [value(item) for item in block["policies"]]
            for row in rows()
            for block in row["learned"]
        ]
    assert not any(
        item["is_maximum"]
        for row in rows()
        for block in row["learned"]
        for policy in block["policies"]
        for part in policy["phases"]
        for item in part["percentiles"]
    )


def test_the_learned_wait_facts_match_the_report():
    text = flat(guide())
    rising = {"before": {LED: 0, PEAK: 0}, "after": {LED: 0, PEAK: 0}}
    for name, counts in rising.items():
        for row in rows():
            for policy in counts:
                waits = [wait(learned(row, a)[policy], name) for a in CONFIG.alphas]
                counts[policy] += waits[0] < waits[1] < waits[2]
    assert rising == {"before": {LED: 9, PEAK: 9}, "after": {LED: 7, PEAK: 7}}
    best = [
        head(row)
        for row in rows()
        if min(CONFIG.alphas, key=lambda a: wait(learned(row, a)[LED], "after"))
        == "0.5"
    ]
    assert best == [["recovery", "0.8"], ["move", "0.5"]]
    assert all(
        min(CONFIG.alphas, key=lambda a: wait(learned(row, a)[LED], "after"))
        in ("0.125", "0.5")
        for row in rows()
    )
    for alpha in CONFIG.alphas:
        shorter = [
            row["scenario"]
            for row in rows()
            if wait(learned(row, alpha)[PROBED], "after")
            < wait(learned(row, alpha)[LED], "after")
        ]
        assert len(shorter) == 8
        assert shorter.count("recovery") == shorter.count("move") == 3
    for row in rows("slow-down") + rows("recovery"):
        queue = wait(by_name(row["reference"])["shortest-queue"], "after")
        for alpha in CONFIG.alphas:
            for item in learned(row, alpha).values():
                assert wait(item, "after") > queue
    for sentence in (
        "Before the change, a smaller alpha gives a shorter mean wait for learned "
        "expected delay and for peak EWMA in each of the 9 rows. After the "
        "change, that is true in 7 of the 9 rows for each of the two policies.",
        "After the change, learned expected delay has its shortest mean wait at "
        "the alpha 0.5 in 2 rows. These rows are `recovery` at the load 0.8 and "
        "`move` at the load 0.5.",
        "Probed expected delay has a shorter mean wait after the change than "
        "learned expected delay in 8 of the 9 rows at each alpha. At each alpha, "
        "it is shorter in each `recovery` and `move` row.",
        "Shortest queue waits less after the change than each learned policy, at "
        "each alpha, in each `slow-down` and `recovery` row.",
    ):
        assert sentence in text, sentence


def test_the_learned_tail_facts_match_the_report():
    text = flat(guide())
    lower = [
        head(row)
        for row in rows()
        if p99(learned(row, "0.125")[PROBED]) < p99(learned(row, "0.125")[LED])
    ]
    assert lower == [["slow-down", "0.95"]] + [
        head(row) for row in rows("recovery") + rows("move")
    ]
    for row in rows("slow-down"):
        found = learned(row, "0.125")
        assert (
            phase(found[PROBED], "after")["requests_per_replica"][3]
            > phase(found[LED], "after")["requests_per_replica"][3]
        )
    for sentence in (
        "At the alpha 0.125, probed expected delay has a lower p99 after the "
        "change than learned expected delay in each `recovery` and `move` row. "
        "In 2 of the 3 `slow-down` rows, its p99 is higher.",
        "In each `slow-down` row at this alpha, it sends more requests to the "
        "slow replica after the change than learned expected delay.",
    ):
        assert sentence in text, sentence


def test_the_stale_estimate_table_and_facts_match_the_report():
    (stale,) = tables(STALE_HEADER)
    text = flat(guide())

    assert stale == [
        [
            row["load"],
            block["alpha"],
            str(found[LED]["estimates_at_change_ns"][3]),
            str(found[LED]["estimates_ns"][3]),
            str(phase(found[LED], "after")["requests_per_replica"][3]),
            str(phase(found[PROBED], "after")["requests_per_replica"][3]),
        ]
        for row in rows("recovery")
        for block in row["learned"]
        for found in [by_name(block["policies"])]
    ]
    low, *high = rows("recovery")
    probed = []
    for alpha in CONFIG.alphas:
        found = learned(low, alpha)
        assert phase(found[LED], "after")["requests_per_replica"][3] == 0
        assert found[LED]["estimates_ns"][3] == found[LED]["estimates_at_change_ns"][3]
        probed.append(phase(found[PROBED], "after")["requests_per_replica"][3])
    assert probed == [30, 130, 116]
    assert [learned(low, a)[PROBED]["estimates_ns"][3] for a in CONFIG.alphas] == [
        1110248,
        1284571,
        1378709,
    ]
    half = learned(low, "0.5")
    counts = [
        phase(learned(row, alpha)[LED], "after")["requests_per_replica"][3]
        for row in high
        for alpha in CONFIG.alphas
    ]
    ends = [
        learned(row, alpha)[LED]["estimates_ns"][3]
        for row in high
        for alpha in CONFIG.alphas
    ]
    assert [min(counts), max(counts)] == [78, 127]
    assert [min(ends), max(ends)] == [975240, 1256417]
    for sentence in (
        "At the load 0.5, learned expected delay sends no request to replica 3 "
        "after it recovers, at each alpha. Its estimate at the end is the "
        "estimate at the change.",
        "With the probe, replica 3 gets 30, 130 and 116 requests after the change "
        "at the alphas 0.125, 0.5 and 1. Its estimate at the end is 1110248, "
        "1284571 and 1378709 ns. At the alpha 0.5, the mean wait after "
        f"the change goes down from {phase(half[LED], 'after')['mean_wait_ns']} ns "
        f"to {phase(half[PROBED], 'after')['mean_wait_ns']} ns.",
        "At the loads 0.8 and 0.95, learned expected delay sends 78 to 127 "
        "requests to replica 3 after the change. Its estimate at the end is "
        "975240 to 1256417 ns.",
    ):
        assert sentence in text, sentence


def test_the_move_balance_table_and_facts_match_the_report():
    (balance,) = tables(BALANCE_HEADER)
    text = flat(guide())
    (row,) = [row for row in rows("move") if row["load"] == "0.5"]

    def line(alpha, item):
        after = phase(item, "after")
        counts = " ".join(str(value) for value in after["requests_per_replica"])
        return [alpha, item["policy"], after["mean_wait_ns"], counts]

    assert balance == [line("-", item) for item in row["reference"]] + [
        line(block["alpha"], item)
        for block in row["learned"]
        for item in block["policies"]
    ]
    reference = by_name(row["reference"])
    counts = {
        name: phase(item, "after")["requests_per_replica"]
        for name, item in reference.items()
    }
    assert counts["current-expected-delay"][0] == 0
    assert counts["stale-expected-delay"][3] == 0
    assert counts["stale-weighted-round-robin"][0] == 154
    found = [
        phase(learned(row, alpha)[LED], "after")["requests_per_replica"]
        for alpha in CONFIG.alphas
    ]
    assert [item[0] for item in found] == [12, 6, 10]
    assert [item[3] for item in found] == [37, 91, 116]
    stale = phase(reference["stale-weighted-round-robin"], "after")["mean_wait_ns"]
    for sentence in (
        "Current expected delay sends no request to replica 0 after the change. "
        "Stale expected delay sends no request to replica 3, which is now fast.",
        "Stale weighted round-robin sends 154 requests to replica 0 after the "
        f"change, and it waits {stale} ns.",
        "At the alphas 0.125, 0.5 and 1, learned expected delay sends 12, 6 and "
        "10 requests to replica 0. It sends 37, 91 and 116 requests to replica 3.",
        f"The change time is {row['change_ns']} ns, and the arrival span is "
        f"{row['arrival_span_ns']} ns.",
    ):
        assert sentence in text, sentence


def test_the_balancer_steps_follow_from_the_facts():
    section = guide().split("\n## What this changes for a load balancer\n", 1)[1]
    text = flat(section.split("\n## ", 1)[0])

    for sentence in (
        "1. Give the results before and after a change of speed, not only for "
        "the whole run.",
        "After the change, that is not true in 2 rows.",
        "2. Do not keep static weights after a change.",
        "waits 13.17 to 275.38 times as long as current expected delay",
        "3. Send some requests to each replica.",
        "A probe of each 50th request removes that stale estimate.",
        "4. Compare a learned policy with shortest queue.",
        "Each factor of this model changes one time, at one instant.",
        "This model thus does not predict the latency of vLLM behind a load "
        "balancer.",
    ):
        assert sentence in text, sentence
    assert CONFIG.probe_every == 50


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
