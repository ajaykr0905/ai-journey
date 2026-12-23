"""Tests that the replica speeds guide states what the sealed report holds."""

import re
import shlex
from fractions import Fraction
from pathlib import Path

from ai_journey import speeds_cli
from ai_journey.dispatch_services import service_samples
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.speeds_config import load_config
from ai_journey.speeds_replicas import POLICIES, POLICY_RULES
from ai_journey.speeds_report import EVIDENCE_BOUNDARY, fleet_text, summary_lines
from test_speeds_report import UNSTABLE_EQUAL, report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/replica-speeds-lab.md"
PATH = ROOT / "config/speeds.json"
CONFIG = load_config(PATH)
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
POLICY_HEADER = (
    "| Fleet | Load | Random | Round-robin | Weighted random | Weighted "
    "round-robin | Shortest queue | Shortest expected delay | Least work | "
    "Earliest finish |"
)
SOJOURN_HEADER = POLICY_HEADER + " Least mean sojourn |"
MODEL_HEADER = (
    "| Fleet | Load | Capacity | Weights | Slot probability | Equal split loads "
    "| Equal model | Weighted model |"
)
BALANCE_HEADER = (
    "| Policy | Waited | Most at one replica | Requests per replica | Busy ns "
    "per replica |"
)
SLOW = (1, 1, 1, 4)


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


def policies(row):
    return {item["policy"]: item for item in row["policies"]}


def head(row):
    return [fleet_text(row["fleet"]), row["load"]]


def values(row, key):
    return {name: Fraction(item[key]) for name, item in policies(row).items()}


def p99(row):
    return {
        name: item["percentiles"][-1]["sojourn_ns"]
        for name, item in policies(row).items()
    }


def slow_busy(row, policy):
    busy = policies(row)[policy]["busy_ns"]
    return sum(value for value, factor in zip(busy, row["fleet"]) if factor > 1)


def slow_rows():
    return [row for key, row in rows().items() if key[0] != (1, 1, 1, 1)]


def test_the_mean_wait_sojourn_and_tail_tables_match_the_report():
    (sojourns,) = tables(SOJOURN_HEADER)

    assert len(tables(POLICY_HEADER)) == 2
    waits, tails = tables(POLICY_HEADER)
    assert waits == [
        head(row) + [item["mean_wait_ns"] for item in row["policies"]]
        for row in report()["rows"]
    ]
    assert sojourns == [
        head(row)
        + [item["mean_sojourn_ns"] for item in row["policies"]]
        + [row["least_mean_sojourn"]]
        for row in report()["rows"]
    ]
    assert tails == [
        head(row)
        + [str(item["percentiles"][-1]["sojourn_ns"]) for item in row["policies"]]
        for row in report()["rows"]
    ]
    assert not any(
        item["is_maximum"]
        for row in report()["rows"]
        for block in row["policies"]
        for item in block["percentiles"]
    )


def test_the_model_and_balance_tables_match_the_report():
    (models,) = tables(MODEL_HEADER)
    (balance,) = tables(BALANCE_HEADER)

    assert models == [
        head(row)
        + [
            row["capacity"],
            " ".join(str(value) for value in row["weights"]),
            row["slot_probability"],
            " ".join(row["model"]["equal"]["replica_loads"]),
            row["model"]["equal"]["mean_wait_ns"] or "unstable",
            row["model"]["weighted"]["mean_wait_ns"],
        ]
        for row in report()["rows"]
    ]
    assert balance == [
        [
            item["policy"],
            str(item["waited"]),
            str(item["max_in_replica"]),
            " ".join(str(value) for value in item["requests_per_replica"]),
            " ".join(str(value) for value in item["busy_ns"]),
        ]
        for item in rows()[(SLOW, "0.5")]["policies"]
    ]


def test_the_service_facts_match_the_report():
    service = report()["service"]
    samples = service_samples(CONFIG, SOURCE)
    mean = Fraction(sum(samples), len(samples))
    second = Fraction(sum(value * value for value in samples), len(samples))
    text = flat(guide())

    assert (
        f"The 24 samples have a mean of {service['sample_mean_ns']} ns, and the "
        f"1000 drawn service times have a mean of {service['drawn_mean_ns']} ns."
        in text
    )
    spread = decimal_text(second / mean / mean - 1, 4)
    assert f"the samples is {spread}, so the service times have a small" in text


def test_the_mean_wait_facts_match_the_report():
    text = flat(guide())
    found = rows()
    ratios = []
    for key in UNSTABLE_EQUAL:
        mean = values(found[key], "mean_wait_ns")
        ratios += [mean[name] / mean["weighted-random"] for name in POLICIES[:2]]
    assert decimal_text(min(ratios), 1) == "3.7" and min(ratios) > Fraction(37, 10)
    for row in found.values():
        mean = values(row, "mean_wait_ns")
        assert min(mean, key=mean.get) == "least-work"
        assert mean["weighted-round-robin"] < mean["weighted-random"]
    for row in slow_rows():
        mean = values(row, "mean_wait_ns")
        assert mean["shortest-expected-delay"] > mean["shortest-queue"]
        assert slow_busy(row, "shortest-expected-delay") < slow_busy(
            row, "shortest-queue"
        )
    low = policies(found[(SLOW, "0.5")])
    for sentence in (
        "On the fleet 1-1-1-1, each policy that knows the speeds gives the run "
        "of its blind form.",
        "Least work has the least mean wait in each of the 12 rows.",
        "In the 7 rows where the equal split puts a replica at a load of 1 or "
        "more, random and round-robin wait at least 3.7 times as long as "
        "weighted random.",
        f"random waits {low['random']['mean_wait_ns']} ns on average, and "
        f"weighted random waits {low['weighted-random']['mean_wait_ns']} ns.",
        "Weighted round-robin waits less than weighted random in each of the 12 "
        "rows.",
        "Shortest expected delay waits longer than shortest queue in each of "
        "the 9 rows with a slow replica.",
        "it also gives the slow replicas less busy time than shortest queue",
    ):
        assert sentence in text, sentence


def test_the_sojourn_facts_match_the_report():
    text = flat(guide())
    best = {key: row["least_mean_sojourn"] for key, row in rows().items()}

    assert {key for key, name in best.items() if name == "earliest-finish"} == {
        (fleet, "0.5") for fleet in CONFIG.fleets if fleet != (1, 1, 1, 1)
    }
    assert sum(name == "least-work" for name in best.values()) == 9
    for row in slow_rows():
        assert slow_busy(row, "earliest-finish") < slow_busy(row, "least-work")
    for sentence in (
        "Least work has the least mean sojourn time in 9 rows. Earliest finish "
        "has it in the other 3 rows, at the load 0.5 on each fleet with a slow "
        "replica.",
        "In each of the 9 rows with a slow replica, earliest finish gives the "
        "slow replicas less busy time than least work.",
    ):
        assert sentence in text, sentence


def test_the_tail_facts_match_the_report():
    text = flat(guide())
    least = {}
    for key, row in rows().items():
        tail = p99(row)
        least[key] = min(tail, key=tail.get)
    assert {key for key, name in least.items() if name == "earliest-finish"} == {
        ((1, 1, 1, 2), "0.5"),
        ((1, 1, 2, 2), "0.5"),
        (SLOW, "0.5"),
        (SLOW, "0.8"),
    }
    assert sum(name == "least-work" for name in least.values()) == 8
    for row in slow_rows():
        tail, mean = p99(row), values(row, "mean_wait_ns")
        assert tail["shortest-expected-delay"] < tail["shortest-queue"]
        assert mean["shortest-expected-delay"] > mean["shortest-queue"]
    low = p99(rows()[(SLOW, "0.5")])
    for sentence in (
        f"random gives a p99 of {low['random']} ns, and earliest finish gives "
        f"{low['earliest-finish']} ns.",
        "Earliest finish has the least p99 in 4 rows: at the load 0.5 on each "
        "fleet with a slow replica, and on the fleet 1-1-1-4 at the load 0.8. "
        "Least work has the least p99 in the other 8 rows.",
        "Shortest expected delay has a lower p99 than shortest queue in each of "
        "the 9 rows with a slow replica, and its mean wait is longer in each of "
        "them.",
    ):
        assert sentence in text, sentence


def test_the_model_facts_match_the_report():
    text = flat(guide())
    found = rows()
    unstable = {
        key for key, row in found.items() if not row["model"]["equal"]["mean_wait_ns"]
    }
    low, high = found[(SLOW, "0.5")], found[(SLOW, "0.95")]

    assert unstable == UNSTABLE_EQUAL and len(unstable) == 7
    assert {key[1] for key in unstable if key[0] == SLOW} == set(CONFIG.loads)
    assert found[((1, 1, 1, 1), "0.8")]["model"]["equal"]["mean_wait_ns"] == (
        "2329449.4"
    )
    for row, name in ((low, "low"), (high, "high")):
        run = policies(row)["weighted-random"]["mean_wait_ns"]
        model = row["model"]["weighted"]["mean_wait_ns"]
        assert f"weighted random waits {run} ns, and the weighted model gives " in (
            text
        ), name
        assert f"model gives {model} ns." in text, name
    assert 2 * Fraction(policies(high)["weighted-random"]["mean_wait_ns"]) < Fraction(
        high["model"]["weighted"]["mean_wait_ns"]
    )
    for sentence in (
        "`rho * C * f[r] / n`",
        "The equal split puts a replica at a load of 1 or more in 7 of the 12 " "rows.",
        "both models give the split wait of the dispatch lab, 2329449.4 ns at "
        "the load 0.8.",
        "The round-robin policies are not random splits, so the models do not "
        "apply to them.",
    ):
        assert sentence in text, sentence


def test_the_balance_facts_match_the_report():
    text = flat(guide())
    row = rows()[(SLOW, "0.5")]
    found = policies(row)
    span = row["arrival_span_ns"]

    for name in ("random", "round-robin"):
        assert found[name]["busy_ns"][3] > span
    assert found["weighted-round-robin"]["requests_per_replica"][3] == 77
    assert found["shortest-expected-delay"]["requests_per_replica"][3] == 0
    assert found["earliest-finish"]["requests_per_replica"][3] == 2
    assert found["least-work"]["requests_per_replica"][3] == 64
    for sentence in (
        f"Its busy time is longer than the arrival span of {span} ns",
        "Weighted round-robin sends 77 requests to the slow replica, about 1 in " "13,",
        "Shortest expected delay sends no request to the slow replica at this " "load.",
        "each fast replica holds 4 or more requests.",
        "Earliest finish sends 2 requests to the slow replica, and least work "
        "sends 64.",
    ):
        assert sentence in text, sentence


def test_the_balancer_steps_follow_from_the_facts():
    section = guide().split("\n## What this changes for a load balancer\n", 1)[1]
    text = flat(section.split("\n## ", 1)[0])

    assert all(Fraction(load) < 1 for load in CONFIG.loads)
    for sentence in (
        "1. Give the speed of each replica beside each result",
        "an equal split overloads a slow replica in 7 of the 12 rows, and the "
        "fleet load stays below 1 in each row.",
        "2. Set the weights from a measured speed of each replica.",
        "shortest expected delay has a longer mean wait than shortest queue, "
        "but a lower p99.",
        "4. Least work and earliest finish know each service time.",
        "the policy with the least mean sojourn time changes with the load.",
        "This model thus does not predict the latency of vLLM behind a load "
        "balancer.",
    ):
        assert sentence in text, sentence


def test_the_guide_states_the_lines_that_the_commands_print():
    lines = summary_lines(report())
    kinds = [line.split()[0] for line in lines]
    text = flat(guide())

    assert len(lines) == 2 * len(report()["rows"]) + 1
    assert kinds.count("speeds") == kinds.count("tail") == 12
    assert kinds[-1].startswith("speeds=")
    assert "It prints two lines for each row." in text
    assert "Then it prints the seal last." in text
    assert (
        "A pass prints one line with the seal, the counts and the number of rows "
        "with an unstable equal split." in text
    )


def test_the_rules_section_gives_each_rule_and_policy():
    rules = flat(guide().split("\n## Rules\n", 1)[1].split("\n## ", 1)[0])

    assert set(report()["rules"]) == {
        "arrivals",
        "choice",
        "service",
        "fleet",
        "speeds",
        "policies",
        "model",
        "percentile",
    }
    for label in (
        "- Arrivals:",
        "- Fleet:",
        "- Load:",
        "- Service:",
        "- Speeds:",
        "- Weights:",
        "- Replica choice:",
        "- Percentiles:",
    ):
        assert label in rules, label
    for policy in POLICIES:
        assert f"- `{policy}`:" in rules, policy
    assert set(POLICY_RULES) == set(POLICIES)
    assert "`C = sum(1 / f[r])`" in rules
    assert "`rho * C * slot_ns / mean(S)`" in rules
    assert "`s[i] * f[r]`" in rules
    assert "`lcm(f) / f[r]`" in rules
    assert "`(count + 1) * f[r]`" in rules


def test_the_commands_parse_and_name_real_files():
    text = guide()
    block = text.split("```bash\n", 1)[1].split("```", 1)[0]
    commands = [shlex.split(line) for line in block.replace("\\\n", " ").splitlines()]

    assert len(commands) == 2
    for argv in commands:
        assert argv[:4] == ["PYTHONPATH=src", "python", "-m", "ai_journey.speeds_cli"]
        args = speeds_cli.build_parser().parse_args(argv[4:])
        assert (ROOT / args.config).resolve() == PATH
    assert f"`{speeds_cli.PROG}`" in text


def test_the_guide_names_the_seal_and_the_boundary():
    text = flat(guide())

    assert f"`{report()['report_sha256']}`" in text
    for key, value in EVIDENCE_BOUNDARY.items():
        if type(value) is bool:
            assert f"`{key}`" in text, key
    assert "`new_measurement` and `server_ran` are false." in text
    assert "not as a measurement" in text


def test_the_guide_is_ascii_and_narrow_outside_its_tables():
    text = guide()

    assert text.isascii()
    assert all(
        len(line) <= 82 for line in text.splitlines() if not line.startswith("|")
    )
    assert "/Users/" not in text
    assert re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text) is None
