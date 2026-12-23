"""Tests that the learned speeds guide states what the sealed report holds."""

import shlex
from fractions import Fraction
from pathlib import Path

from ai_journey import learned_cli
from ai_journey.learned_config import load_config
from ai_journey.learned_replicas import LEARNED_POLICIES
from ai_journey.learned_report import EVIDENCE_BOUNDARY, REFERENCE, summary_lines
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.speeds_report import fleet_text
from test_learned_report import report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/learned-speeds-lab.md"
PATH = ROOT / "config/learned.json"
CONFIG = load_config(PATH)
REFERENCE_HEADER = (
    "| Fleet | Load | Round-robin | Weighted round-robin | Shortest queue | "
    "Shortest expected delay |"
)
LEARNED_HEADER = (
    "| Fleet | Load | Alpha | Learned expected delay | Learned weighted "
    "round-robin | Peak EWMA |"
)
ESTIMATE_HEADER = (
    "| Fleet | Load | Learned expected delay | Learned weighted round-robin | "
    "Peak EWMA |"
)
BALANCE_HEADER = (
    "| Alpha | Policy | Waited | Most at one replica | Requests per replica | "
    "Busy ns per replica |"
)
EQUAL = (1, 1, 1, 1)
SLOW = (1, 1, 1, 4)
LED, LWRR, PEAK = LEARNED_POLICIES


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


def rows():
    return {(tuple(row["fleet"]), row["load"]): row for row in report()["rows"]}


def slow_rows():
    return [row for key, row in rows().items() if key[0] != EQUAL]


def by_name(blocks):
    return {item["policy"]: item for item in blocks}


def learned(row, alpha):
    (block,) = [item for item in row["learned"] if item["alpha"] == alpha]
    return by_name(block["policies"])


def wait(item):
    return Fraction(item["mean_wait_ns"])


def p99(item):
    return item["percentiles"][-1]["sojourn_ns"]


def head(row):
    return [fleet_text(row["fleet"]), row["load"]]


def test_the_reference_tables_match_the_report():
    waits, tails = tables(REFERENCE_HEADER)

    assert waits == [
        head(row) + [item["mean_wait_ns"] for item in row["reference"]]
        for row in report()["rows"]
    ]
    assert tails == [
        head(row) + [str(p99(item)) for item in row["reference"]]
        for row in report()["rows"]
    ]


def test_the_learned_wait_and_tail_tables_match_the_report():
    waits, tails = tables(LEARNED_HEADER)

    assert waits == [
        head(row)
        + [block["alpha"]]
        + [item["mean_wait_ns"] for item in block["policies"]]
        for row in report()["rows"]
        for block in row["learned"]
    ]
    assert tails == [
        head(row) + [block["alpha"]] + [str(p99(item)) for item in block["policies"]]
        for row in report()["rows"]
        for block in row["learned"]
    ]
    assert not any(
        item["is_maximum"]
        for row in report()["rows"]
        for block in row["learned"]
        for policy in block["policies"]
        for item in policy["percentiles"]
    )


def test_the_estimate_and_balance_tables_match_the_report():
    (estimates,) = tables(ESTIMATE_HEADER)
    (balance,) = tables(BALANCE_HEADER)

    assert estimates == [
        head(row)
        + [
            " ".join(str(value) for value in item["estimates_ns"])
            for item in learned(row, "0.125").values()
        ]
        for row in report()["rows"]
    ]
    assert balance == [
        [
            block["alpha"],
            item["policy"],
            str(item["waited"]),
            str(item["max_in_replica"]),
            " ".join(str(value) for value in item["requests_per_replica"]),
            " ".join(str(value) for value in item["busy_ns"]),
        ]
        for block in rows()[(SLOW, "0.5")]["learned"]
        for item in block["policies"]
    ]


def test_the_service_facts_match_the_report():
    service = report()["service"]

    assert (
        f"The 24 samples have a mean of {service['sample_mean_ns']} ns, and the "
        f"1000 drawn service times have a mean of {service['drawn_mean_ns']} ns."
        in flat(guide())
    )


def test_the_mean_wait_facts_match_the_report():
    text = flat(guide())
    found = rows()
    rising = {LED: 0, LWRR: 0, PEAK: 0}
    ratios = {LED: [], PEAK: []}
    for row in found.values():
        queue = wait(by_name(row["reference"])["shortest-queue"])
        for policy in rising:
            waits = [wait(learned(row, alpha)[policy]) for alpha in CONFIG.alphas]
            rising[policy] += waits[0] < waits[1] < waits[2]
            if policy in ratios:
                ratios[policy].append(waits[2] / waits[0])
            assert all(value > queue for value in waits)
        last = {name: wait(item) for name, item in learned(row, "1").items()}
        assert max(last, key=last.get) == PEAK
    assert rising == {LED: 12, LWRR: 6, PEAK: 12}
    assert [decimal_text(min(ratios[LED]), 2), decimal_text(max(ratios[LED]), 2)] == [
        "1.17",
        "3.29",
    ]
    assert [
        decimal_text(min(ratios[PEAK]), 2),
        decimal_text(max(ratios[PEAK]), 2),
    ] == ["1.58", "4.70"]
    faster = []
    for row in slow_rows():
        expected = wait(by_name(row["reference"])["shortest-expected-delay"])
        faster.append(wait(learned(row, "0.125")[LED]) < expected)
    assert sum(faster) == 8
    for load in CONFIG.loads:
        row = found[(EQUAL, load)]
        queue = wait(by_name(row["reference"])["shortest-queue"])
        assert wait(learned(row, "0.125")[LED]) <= Fraction(104, 100) * queue
    low = found[(SLOW, "0.5")]
    for sentence in (
        "A smaller alpha gives a shorter mean wait for learned expected delay "
        "and for peak EWMA in each of the 12 rows. For learned weighted "
        "round-robin, that is not true in 6 rows.",
        "Learned expected delay at the alpha 1 waits 1.17 to 3.29 times as long "
        "as at the alpha 0.125. For peak EWMA, the range is 1.58 to 4.70.",
        "At the alpha 1, peak EWMA has the longest mean wait of the three "
        "learned policies in each of the 12 rows.",
        "Shortest queue waits less than each learned policy, at each alpha, in "
        "each of the 12 rows.",
        "learned expected delay waits less than shortest expected delay in 8 of "
        "the 9 rows with a slow replica.",
        f"learned expected delay waits {learned(low, '0.125')[LED]['mean_wait_ns']}"
        " ns, and shortest expected delay waits "
        f"{by_name(low['reference'])['shortest-expected-delay']['mean_wait_ns']} ns.",
        "On the fleet 1-1-1-1, learned expected delay at the alpha 0.125 waits "
        "at most 1.04 times as long as shortest queue.",
    ):
        assert sentence in text, sentence


def test_the_tail_facts_match_the_report():
    text = flat(guide())
    least = 0
    for row in rows().values():
        tails = {name: p99(item) for name, item in learned(row, "0.125").items()}
        least += min(tails, key=tails.get) == LED
    assert least == 10
    for row in slow_rows():
        queue = by_name(row["reference"])["shortest-queue"]
        assert p99(learned(row, "0.125")[LED]) < p99(queue)
        assert wait(learned(row, "0.125")[LED]) > wait(queue)
    for sentence in (
        "At the alpha 0.125, learned expected delay has the least p99 of the "
        "three learned policies in 10 of the 12 rows.",
        "At the alpha 0.125, learned expected delay has a lower p99 than "
        "shortest queue in each of the 9 rows with a slow replica.",
    ):
        assert sentence in text, sentence


def test_the_estimate_facts_match_the_report():
    text = flat(guide())
    for row in slow_rows():
        for item in learned(row, "0.125").values():
            pairs = list(zip(row["fleet"], item["estimates_ns"]))
            slow = [value for factor, value in pairs if factor > 1]
            fast = [value for factor, value in pairs if factor == 1]
            assert min(slow) > max(fast)
    for row in rows().values():
        for alpha in CONFIG.alphas:
            found = learned(row, alpha)
            assert sum(found[PEAK]["estimates_ns"]) > sum(found[LED]["estimates_ns"])
    for sentence in (
        "In each of the 9 rows with a slow replica, each learned policy puts "
        "each slow replica above each fast replica.",
        "At each alpha in each of the 12 rows, their sum is above the sum of "
        "the work estimates of learned expected delay.",
    ):
        assert sentence in text, sentence


def test_the_balance_facts_match_the_report():
    text = flat(guide())
    row = rows()[(SLOW, "0.5")]
    slow = {
        policy: [
            learned(row, alpha)[policy]["requests_per_replica"][3]
            for alpha in CONFIG.alphas
        ]
        for policy in LEARNED_POLICIES
    }
    reference = by_name(row["reference"])

    assert slow == {LED: [1, 1, 1], LWRR: [77, 81, 87], PEAK: [5, 7, 22]}
    assert reference["shortest-expected-delay"]["requests_per_replica"][3] == 0
    assert reference["weighted-round-robin"]["requests_per_replica"][3] == 77
    for sentence in (
        "Learned expected delay sends 1 request to the slow replica at each "
        "alpha. Shortest expected delay sends no request there at this load.",
        "Learned weighted round-robin sends 77, 81 and 87 requests to the slow "
        "replica at the alphas 0.125, 0.5 and 1. Weighted round-robin with the "
        "factor weights sends 77.",
        "Peak EWMA sends 5, 7 and 22 requests to the slow replica.",
        f"The arrival span is {row['arrival_span_ns']} ns.",
    ):
        assert sentence in text, sentence


def test_the_balancer_steps_follow_from_the_facts():
    section = guide().split("\n## What this changes for a load balancer\n", 1)[1]
    text = flat(section.split("\n## ", 1)[0])

    for sentence in (
        "1. Give the alpha beside each result of a learned policy.",
        "goes up with the alpha in each of the 12 rows.",
        "2. Do not use the last response only.",
        "3. Compare a learned policy with shortest queue as well as with the "
        "speed-aware policies.",
        "4. Give the mean and the tail together.",
        "The balancer of this model sees each response at its finish, with no "
        "delay, and each replica reports its exact work time.",
        "This model thus does not predict the latency of vLLM behind a load "
        "balancer.",
    ):
        assert sentence in text, sentence


def test_the_guide_states_the_lines_that_the_commands_print():
    lines = summary_lines(report())
    kinds = [line.split()[0] for line in lines]
    text = flat(guide())

    assert kinds.count("reference") == 12
    assert kinds.count("learned") == 12 * len(CONFIG.alphas)
    assert kinds[-1].startswith("learned=")
    assert "it prints one reference line with the mean wait of each reference" in (text)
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
        "choice",
        "service",
        "fleet",
        "speeds",
        "reference",
        "response",
        "estimate",
        "learned",
        "percentile",
    }
    for label in (
        "- Arrivals, fleet, load, service and speeds:",
        "- Response:",
        "- Estimate:",
        "- Peak estimate:",
        "- Prior:",
        "- Percentiles:",
    ):
        assert label in rules, label
    for policy in LEARNED_POLICIES:
        assert f"- `{policy}`:" in rules, policy
    for policy in REFERENCE:
        assert f"`{policy}`" in rules, policy
    assert "`e[r] = e[r] + round(alpha * (v - e[r]))`" in rules
    assert "`max(1, round(10**6 * min(e) / e[r]))`" in rules
    assert "`(c[r] + 1) * e[r]`" in rules
    assert "`finish[j] <= a[i]`" in rules


def test_the_commands_parse_and_name_real_files():
    text = guide()
    block = text.split("```bash\n", 1)[1].split("```", 1)[0]
    commands = [shlex.split(line) for line in block.replace("\\\n", " ").splitlines()]

    assert len(commands) == 2
    for argv in commands:
        assert argv[:4] == ["PYTHONPATH=src", "python", "-m", "ai_journey.learned_cli"]
        args = learned_cli.build_parser().parse_args(argv[4:])
        assert (ROOT / args.config).resolve() == PATH
    assert f"`{learned_cli.PROG}`" in text


def test_the_guide_names_the_seal_and_the_boundary():
    text = flat(guide())

    assert f"`{report()['report_sha256']}`" in text
    for key, value in EVIDENCE_BOUNDARY.items():
        if type(value) is bool:
            assert f"`{key}`" in text, key
    assert "`new_measurement` and `server_ran` are false." in text


def test_the_guide_is_ascii():
    assert guide().isascii()
