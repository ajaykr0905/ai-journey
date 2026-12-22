"""Tests that the replica dispatch guide states what the sealed report holds."""

import re
import shlex
from fractions import Fraction
from pathlib import Path

from ai_journey import dispatch_cli
from ai_journey.dispatch_config import load_config
from ai_journey.dispatch_replicas import POLICIES, POLICY_RULES
from ai_journey.dispatch_report import EVIDENCE_BOUNDARY, summary_lines
from ai_journey.dispatch_services import service_samples
from ai_journey.dispatch_stale import STALE_POLICIES, STALE_POLICY_RULES
from ai_journey.matmul_model_traffic import decimal_text
from test_dispatch_report import report

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/replica-dispatch-lab.md"
PATH = ROOT / "config/dispatch.json"
CONFIG = load_config(PATH)
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
POLICY_HEADER = (
    "| Replicas | Load | Random | Round-robin | Shortest queue | Two choices | "
    "Least work | Central queue |"
)
MODEL_HEADER = (
    "| Replicas | Load | Slot probability | Erlangs | Erlang C | Split model | "
    "Central model | Most in central queue |"
)
BALANCE_HEADER = "| Policy | Waited | Most at one replica | Requests per replica |"
STALE_HEADER = (
    "| Replicas | Load | Read period | Stale shortest queue | Stale two choices | "
    "Stale least work | Counted shortest queue | Counted two choices |"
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


def rows():
    return {(row["replicas"], row["load"]): row for row in report()["rows"]}


def policies(row):
    return {item["policy"]: item for item in row["policies"]}


def test_the_mean_wait_and_tail_tables_match_the_report():
    waits, tails = tables(POLICY_HEADER)

    assert waits == [
        [str(row["replicas"]), row["load"]]
        + [item["mean_wait_ns"] for item in row["policies"]]
        + [row["central"]["mean_wait_ns"]]
        for row in report()["rows"]
    ]
    assert tails == [
        [str(row["replicas"]), row["load"]]
        + [str(item["percentiles"][-1]["sojourn_ns"]) for item in row["policies"]]
        + [str(row["central"]["percentiles"][-1]["sojourn_ns"])]
        for row in report()["rows"]
    ]
    assert not any(
        item["is_maximum"]
        for row in report()["rows"]
        for block in [*row["policies"], row["central"]]
        for item in block["percentiles"]
    )


def test_the_model_table_matches_the_report():
    (found,) = tables(MODEL_HEADER)

    assert found == [
        [
            str(row["replicas"]),
            row["load"],
            row["slot_probability"],
            row["offered_erlangs"],
            row["model"]["erlang_c"],
            row["model"]["split_mean_wait_ns"],
            row["model"]["central_mean_wait_ns"],
            str(row["central"]["max_in_system"]),
        ]
        for row in report()["rows"]
    ]


def test_the_balance_table_matches_the_report():
    (found,) = tables(BALANCE_HEADER)

    assert found == [
        [
            item["policy"],
            str(item["waited"]),
            str(item["max_in_replica"]),
            " ".join(str(value) for value in item["requests_per_replica"]),
        ]
        for item in rows()[(4, "0.8")]["policies"]
    ]


def test_the_stale_and_herd_tables_match_the_report():
    waits, herds = tables(STALE_HEADER)

    for found, key in ((waits, "mean_wait_ns"), (herds, "largest_herd")):
        assert found == [
            [str(row["replicas"]), row["load"], str(block["refresh_ns"])]
            + [str(item[key]) for item in block["policies"]]
            for row in report()["rows"]
            for block in row["stale"]
        ]
    assert len(waits) == len(herds) == 27
    assert [
        item["policy"] for item in report()["rows"][3]["stale"][0]["policies"]
    ] == list(STALE_POLICIES)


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
    assert Fraction(spread) < Fraction(1, 4)
    p50, p90, p99 = (item["service_ns"] for item in service["percentiles"])
    assert f"are {p50}, {p90} and {p99} ns." in text


def test_the_policy_facts_match_the_report():
    text = flat(guide())
    found = rows()

    assert all(row["least_work_matches_central"] for row in found.values())
    assert "In each of the 12 rows, the least-work policy gives each request" in text
    random = policies(found[(8, "0.8")])["random"]
    central = found[(8, "0.8")]["central"]
    assert (
        f"the random split waits {random['mean_wait_ns']} ns on average, and the "
        f"central queue waits {central['mean_wait_ns']} ns." in text
    )
    for replicas in (4, 8):
        for load in CONFIG.loads:
            mean = {
                name: Fraction(item["mean_wait_ns"])
                for name, item in policies(found[(replicas, load)]).items()
            }
            order = sorted(mean, key=mean.get)
            assert order[:2] == ["least-work", "shortest-queue"]
            faster = mean["round-robin"] < mean["two-choices"]
            assert faster == (load != "0.95"), (replicas, load)
    assert "Shortest queue comes second to least work in each row with 4 or 8" in text
    assert "At the loads 0.5 and 0.8 with 4 or 8 replicas, round-robin waits" in text
    assert "At the load 0.95, two choices waits less." in text


def test_the_tail_facts_match_the_report():
    text = flat(guide())
    found = rows()
    low = policies(found[(8, "0.5")])["least-work"]
    high = policies(found[(8, "0.95")])
    pair = policies(found[(2, "0.95")])

    assert (
        low["percentiles"][-1]["sojourn_ns"]
        == report()["service"]["percentiles"][-1]["service_ns"]
    )
    assert f"Only {low['waited']} of 1000 requests wait." in text
    assert (
        f"the random split gives a p99 of {high['random']['percentiles'][-1]['sojourn_ns']}"
        f" ns, and least work gives {high['least-work']['percentiles'][-1]['sojourn_ns']}"
        " ns." in text
    )
    assert (
        pair["shortest-queue"]["percentiles"][-1]["sojourn_ns"]
        < pair["least-work"]["percentiles"][-1]["sojourn_ns"]
    )


def test_the_model_facts_match_the_report():
    text = flat(guide())
    found = rows()
    four = found[(4, "0.8")]
    one = found[(1, "0.95")]

    assert {found[(n, "0.8")]["model"]["split_mean_wait_ns"] for n in (1, 2, 4, 8)} == {
        "2329449.4"
    }
    assert "the split model gives 2329449.4 ns for each replica count." in text
    assert (
        f"the central queue waits {four['central']['mean_wait_ns']} ns. The "
        f"Allen-Cunneen value is {four['model']['central_mean_wait_ns']} ns." in text
    )
    assert (
        f"the run waits {one['central']['mean_wait_ns']} ns and the M/G/1 value is "
        f"{one['model']['split_mean_wait_ns']} ns." in text
    )
    assert 2 * Fraction(one["central"]["mean_wait_ns"]) < Fraction(
        one["model"]["split_mean_wait_ns"]
    )
    assert "This is an approximation, not an exact M/G/n result." in text


def test_the_balance_facts_match_the_report():
    text = flat(guide())
    found = policies(rows()[(4, "0.8")])

    assert found["round-robin"]["requests_per_replica"] == [250] * 4
    for name in ("shortest-queue", "least-work"):
        counts = found[name]["requests_per_replica"]
        assert counts[0] == max(counts), name
    assert found["shortest-queue"]["waited"] == min(
        item["waited"] for item in found.values()
    )
    assert Fraction(found["least-work"]["mean_wait_ns"]) < Fraction(
        found["shortest-queue"]["mean_wait_ns"]
    )
    assert "Round-robin gives each replica 250 requests" in text
    assert "Shortest queue has the fewest requests that wait" in text


def stale_lines(period=None):
    """Each stale block with its row, for one read period or for all."""

    return [
        (row, {item["policy"]: item for item in block["policies"]})
        for row in report()["rows"]
        for block in row["stale"]
        if period is None or block["refresh_ns"] == period
    ]


def wait(item):
    return Fraction(item["mean_wait_ns"])


def test_the_stale_facts_match_the_report():
    text = flat(guide())
    every, longest = stale_lines(), stale_lines(10_000_000)

    assert len(every) == 27 and len(longest) == 9
    for row, stale in every:
        fresh = policies(row)
        assert wait(stale["stale-shortest-queue"]) > wait(fresh["shortest-queue"])
        assert wait(stale["counted-shortest-queue"]) < wait(fresh["random"])
    for row, stale in longest:
        fresh = policies(row)
        assert wait(stale["stale-shortest-queue"]) > wait(fresh["random"])
        assert wait(stale["counted-two-choices"]) < wait(stale["stale-two-choices"])
    (eight,) = [
        stale for row, stale in longest if (row["replicas"], row["load"]) == (8, "0.8")
    ]
    random = policies(rows()[(8, "0.8")])["random"]["mean_wait_ns"]
    stale_wait = eight["stale-shortest-queue"]["mean_wait_ns"]
    counted_wait = eight["counted-shortest-queue"]["mean_wait_ns"]
    for sentence in (
        "In each of the 27 lines, stale shortest queue waits more than the "
        "fresh shortest queue.",
        "With the read period 10000000 ns, stale shortest queue waits more than "
        "random in each of the 9 rows.",
        f"it waits {stale_wait} ns on average, and random waits {random} ns.",
        "Counted shortest queue waits less than random in each of the 27 lines.",
        f"with the read period 10000000 ns, it waits {counted_wait} ns.",
        "counted two choices waits less than stale two choices in each of the "
        "9 rows.",
    ):
        assert sentence in text, sentence


def test_the_herd_facts_match_the_report():
    text = flat(guide())
    every = stale_lines()

    for _, stale in every:
        assert (
            stale["stale-shortest-queue"]["largest_herd"]
            == stale["stale-least-work"]["largest_herd"]
        )
    (last,) = [
        stale
        for row, stale in stale_lines(10_000_000)
        if (row["replicas"], row["load"]) == (8, "0.95")
    ]
    herd = last["stale-shortest-queue"]["largest_herd"]
    counted = max(stale["counted-shortest-queue"]["largest_herd"] for _, stale in every)
    assert (herd, counted) == (102, 15)
    for sentence in (
        "Stale shortest queue and stale least work have the same largest herd "
        "in each of the 27 lines.",
        f"shortest queue sends {herd} requests of one period to one replica.",
        f"The largest herd of counted shortest queue is {counted} or less in "
        "each line.",
    ):
        assert sentence in text, sentence


def test_the_balancer_steps_follow_from_the_stale_facts():
    section = guide().split("\n## What this changes for a load balancer\n", 1)[1]
    text = flat(section.split("\n## ", 1)[0])
    periods = Fraction(CONFIG.refresh_ns[-1]) / Fraction(
        report()["service"]["sample_mean_ns"]
    )
    counted = max(
        stale["counted-shortest-queue"]["largest_herd"] for _, stale in stale_lines()
    )

    assert 9 < periods < 11
    assert all(
        wait(stale["stale-shortest-queue"]) > wait(policies(row)["random"])
        for row, stale in stale_lines(CONFIG.refresh_ns[-1])
    )
    for sentence in (
        "5. Give the read period of the replica state beside each result",
        "a stale shortest queue with a read period of about 10 service times "
        "waits more than a random split.",
        "6. Count the requests that the balancer sent since its last read.",
        f"these counts keep the largest herd at {counted} or less.",
        "The stale board of this model reads at fixed periods with no delay, "
        "and a real load balancer reads at other times.",
    ):
        assert sentence in text, sentence
    assert "sees the replica state late" not in text


def test_the_guide_states_the_lines_that_report_prints():
    lines = summary_lines(report())
    kinds = [line.split()[0] for line in lines]

    stale = sum(len(row["stale"]) for row in report()["rows"])
    assert len(lines) == 2 * len(report()["rows"]) + stale + 1
    assert kinds.count("dispatch") == kinds.count("tail") == 12
    assert kinds.count("stale") == stale == 27
    assert kinds[-1].startswith("dispatch=")
    text = flat(guide())
    assert "It prints two lines for each row." in text
    assert (
        "Then it prints one stale line for each read period of each row with two "
        "or more replicas, and the seal last." in text
    )


def test_the_guide_states_the_line_that_verify_prints():
    stale = sum(len(row["stale"]) for row in report()["rows"])

    assert stale == 27
    assert (
        "A pass prints one line with the seal, the counts and the number of "
        "stale blocks." in flat(guide())
    )


def test_the_rules_section_gives_each_rule_and_policy():
    rules = flat(guide().split("\n## Rules\n", 1)[1].split("\n## ", 1)[0])

    assert set(report()["rules"]) == {
        "arrivals",
        "choice",
        "service",
        "dispatch",
        "policies",
        "board",
        "stale_policies",
        "central",
        "model",
        "percentile",
    }
    for label in (
        "- Arrivals:",
        "- Load:",
        "- Service:",
        "- Replica choice:",
        "- Dispatch:",
        "- Central queue:",
        "- Board:",
        "- Largest herd:",
        "- Percentiles:",
    ):
        assert label in rules, label
    for policy in POLICIES + STALE_POLICIES:
        assert f"- `{policy}`:" in rules, policy
    assert set(POLICY_RULES) == set(POLICIES)
    assert set(STALE_POLICY_RULES) == set(STALE_POLICIES)
    periods = ", ".join(str(item) for item in CONFIG.refresh_ns[:-1])
    assert f"{periods} and {CONFIG.refresh_ns[-1]} ns" in rules
    assert "`b = k * refresh_ns`" in rules
    assert "`max(0, free - b)`" in rules
    for row in report()["rows"]:
        assert bool(row["stale"]) == (row["replicas"] > 1)
    assert "Each stale and counted policy runs only for 2, 4 and 8 replicas." in rules
    assert "`rho * n * slot_ns / mean(S)`" in rules
    assert "`max(a[i], f)`" in rules


def test_the_commands_parse_and_name_real_files():
    text = guide()
    block = text.split("```bash\n", 1)[1].split("```", 1)[0]
    commands = [shlex.split(line) for line in block.replace("\\\n", " ").splitlines()]

    assert len(commands) == 2
    for argv in commands:
        assert argv[:4] == ["PYTHONPATH=src", "python", "-m", "ai_journey.dispatch_cli"]
        args = dispatch_cli.build_parser().parse_args(argv[4:])
        assert (ROOT / args.config).resolve() == PATH
    assert f"`{dispatch_cli.PROG}`" in text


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
