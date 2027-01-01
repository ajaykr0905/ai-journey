"""Tests that the priority classes guide states what the sealed report holds."""

import shlex
from fractions import Fraction
from pathlib import Path

from ai_journey import priority_cli
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.priority_config import load_config
from ai_journey.priority_report import EVIDENCE_BOUNDARY
from test_priority_report import block, p99, report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/priority-classes-lab.md"
PATH = ROOT / "config/priority.json"
CONFIG = load_config(PATH)
CLASSES = ("interactive", "batch")
HEADER = "| Load | Share | Class | FIFO | Strict |"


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
    return report()["rows"]


def row(load, share):
    (found,) = [
        item for item in rows() if (item["load"], item["share"]) == (load, share)
    ]
    return found


def mean(item):
    return Fraction(item["mean_wait_ns"])


def expected(policies, value):
    return [
        [found["load"], str(found["share"]), group]
        + [value(block(found, policy, group)) for policy in policies]
        for found in rows()
        for group in CLASSES
    ]


def test_the_guide_runs_the_commands_of_the_cli_on_the_pinned_config():
    text = guide()
    commands = [
        shlex.split(part.replace("\\\n", " "))
        for part in text.split("```bash\n")[1].split("```")[0].split("PYTHONPATH=src ")
        if part.strip()
    ]

    assert [command[3] for command in commands] == ["report", "verify"]
    assert all(
        command[:3] == ["python", "-m", "ai_journey.priority_cli"]
        for command in commands
    )
    assert commands[0][4:6] == ["--config", "config/priority.json"]
    assert f"`{priority_cli.PROG}`" in text
    for code in (0, 1, 2, 130):
        assert str(code) in flat(text.split("## Rules")[0])


def test_the_guide_states_the_evidence_boundary():
    text = flat(guide())

    assert EVIDENCE_BOUNDARY["new_measurement"] is False
    assert "The lab makes no new measurement, and no server ran for it." in text
    assert "No NVIDIA GPU or vLLM ran for this lab." in text
    assert "The replicas, the classes, the queue and the policies are a model." in text


def test_the_service_and_class_counts_match_the_report():
    text = flat(guide())
    service = report()["service"]
    counts = [row("0.5", share)["interactive_requests"] for share in CONFIG.shares]

    assert (
        f"The 24 samples have a mean of {service['sample_mean_ns']} ns, and the "
        f"2000 drawn service times have a mean of {service['drawn_mean_ns']} ns."
    ) in text
    assert (
        f"is {counts[0]}, {counts[1]} and {counts[2]} requests for the shares 20, "
        "50 and 80."
    ) in text
    assert all(
        found["interactive_requests"] == counts[CONFIG.shares.index(found["share"])]
        for found in rows()
    )


def test_the_fifo_and_strict_tables_match_the_report():
    means, tails = tables(HEADER)

    assert means == expected(("fifo", "strict"), lambda item: item["mean_wait_ns"])
    assert tails == expected(("fifo", "strict"), lambda item: str(p99(item)))
    assert not any(
        part["is_maximum"]
        for found in rows()
        for policy in found["policies"]
        for group in policy["classes"]
        for part in group["percentiles"]
    )


def test_the_strict_facts_match_the_report():
    text = flat(guide())
    for found in rows():
        assert mean(block(found, "strict", "interactive")) < mean(
            block(found, "fifo", "interactive")
        )
        assert mean(block(found, "strict", "batch")) > mean(
            block(found, "fifo", "batch")
        )
    for load in CONFIG.loads:
        tails = [
            p99(block(row(load, share), "strict", "batch")) for share in CONFIG.shares
        ]
        assert tails == sorted(tails)
    for share in CONFIG.shares:
        tails = [
            p99(block(row(load, share), "strict", "batch")) for load in CONFIG.loads
        ]
        assert tails == sorted(tails)
    high = row("0.95", 80)
    strict, fifo = (
        p99(block(high, "strict", "batch")),
        p99(block(high, "fifo", "batch")),
    )
    at_share = [
        p99(block(row("0.95", share), "strict", "batch")) for share in CONFIG.shares
    ]
    for sentence in (
        "In each of the 9 rows, strict priority gives the interactive class a "
        "shorter mean wait than FIFO. In each row, it gives the batch class a "
        "longer mean wait.",
        f"the strict batch p99 wait is {strict} ns. The FIFO value is {fifo} ns, so "
        f"strict priority waits {decimal_text(Fraction(strict, fifo), 2)} times as "
        "long.",
        f"At the load 0.95, the strict batch p99 wait is {at_share[0]} ns at the "
        f"share 20. It is {at_share[1]} ns at the share 50 and {at_share[2]} ns at "
        "the share 80.",
    ):
        assert sentence in text, sentence


WEIGHTED = ("weighted-2", "weighted-4", "weighted-8")
WEIGHTED_HEADER = "| Load | Share | Class | Weighted 2 | Weighted 4 | Weighted 8 |"
LONGEST_HEADER = (
    "| Load | Share | FIFO | Strict | Weighted 2 | Weighted 4 | Weighted 8 |"
)
POLICIES = ("fifo", "strict", *WEIGHTED)


def test_the_weighted_tables_match_the_report():
    means, tails = tables(WEIGHTED_HEADER)
    (longest,) = tables(LONGEST_HEADER)

    assert means == expected(WEIGHTED, lambda item: item["mean_wait_ns"])
    assert tails == expected(WEIGHTED, lambda item: str(p99(item)))
    assert longest == [
        [found["load"], str(found["share"])]
        + [str(block(found, policy, "batch")["max_wait_ns"]) for policy in POLICIES]
        for found in rows()
    ]


def test_the_weighted_facts_match_the_report():
    text = flat(guide())
    for found in rows():
        order = [
            mean(block(found, policy, "interactive"))
            for policy in ("strict", "weighted-8", "weighted-4", "weighted-2")
        ]
        assert order == sorted(order) and len(set(order)) == 4
        slower = mean(block(found, "weighted-2", "interactive")) > mean(
            block(found, "fifo", "interactive")
        )
        assert slower == (found["share"] == 80 and found["load"] != "0.5")
    high = row("0.95", 80)
    tails = [
        p99(block(high, policy, "batch")) for policy in ("strict", *WEIGHTED[::-1])
    ]
    assert tails == sorted(tails, reverse=True)
    longest = [block(high, policy, "batch")["max_wait_ns"] for policy in POLICIES]
    for sentence in (
        "In each of the 9 rows, the interactive mean wait goes up as the weight "
        "goes down.",
        "Thus at the loads 0.8 and 0.95 with the share 80, the weight 2 gives the "
        "interactive class a longer mean wait than FIFO.",
        f"the batch p99 wait is {tails[0]} ns with strict priority. It is "
        f"{tails[1]} ns with the weight 8, {tails[2]} ns with the weight 4 and "
        f"{tails[3]} ns with the weight 2.",
        f"The longest batch wait goes from {longest[1]} ns with strict priority to "
        f"{longest[2]} ns with the weight 2.",
    ):
        assert sentence in text, sentence


CONSERVATION_HEADER = (
    "| Load | Share | FIFO | Strict | Weighted 2 | Weighted 4 | Weighted 8 | "
    "Spread | Holds |"
)


def test_the_conservation_table_matches_the_report():
    (found,) = tables(CONSERVATION_HEADER)

    assert found == [
        [item["load"], str(item["share"])]
        + [value["value"] for value in item["conservation"]["weighted_mean_wait_ns"]]
        + [
            item["conservation"]["relative_spread"],
            "yes" if item["conservation"]["holds"] else "no",
        ]
        for item in rows()
    ]


def test_the_conservation_facts_match_the_report():
    text = flat(guide())
    spreads = [Fraction(item["conservation"]["relative_spread"]) for item in rows()]
    high = row("0.95", 80)
    ratio = mean(block(high, "strict", "batch")) / mean(block(high, "fifo", "batch"))

    assert all(item["conservation"]["holds"] for item in rows())
    assert all(item["conservation"]["tolerance"] == "0.0500" for item in rows())
    assert CONFIG.tolerance == "0.05"
    for sentence in (
        "The law holds in each of the 9 rows.",
        f"The spread goes from {decimal_text(min(spreads), 4)} to "
        f"{decimal_text(max(spreads), 4)}.",
        f"strict priority gives the batch class {decimal_text(ratio, 2)} times the "
        "FIFO mean wait.",
        "The spread is the noise of one seeded run of 2000 requests",
        "the spread is at most the tolerance 0.05 of the config.",
    ):
        assert sentence in text, sentence


def test_the_guide_states_what_the_lab_is_a_model_of_and_what_a_real_test_needs():
    text = flat(guide())

    assert "It is not a test of a server." in text
    assert "A real test needs a server that accepts a class with each request" in text
    assert "several runs for each setting to measure the run-to-run noise." in text
