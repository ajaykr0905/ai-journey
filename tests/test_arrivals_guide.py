"""Tests that the open-loop arrivals guide states what the sealed report holds."""

import re
import shlex
from pathlib import Path

from ai_journey import arrivals_cli
from ai_journey.arrivals_config import load_config
from ai_journey.arrivals_report import EVIDENCE_BOUNDARY, sealed_report, summary_lines

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/open-loop-arrivals-lab.md"
PATH = ROOT / "config/arrivals.json"
CONFIG = load_config(PATH)
REPORT = sealed_report(CONFIG, (ROOT / CONFIG.source_path).read_bytes())
LOAD_HEADER = (
    "| Load | Slot probability | Waited | Most in system | Mean wait | "
    "M/G/1 mean wait | Busy fraction |"
)
TAIL_HEADER = "| Load | Percentile | Service | Wait | Sojourn |"
CLOSED_HEADER = (
    "| Load | Delayed sends | Sent by schedule end | Largest send lag | "
    "p99 recorded | p99 corrected | p99 hidden |"
)


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def table(header):
    lines = guide().splitlines()
    start = lines.index(header) + 2
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def test_the_load_table_matches_the_report():
    expected = [
        [
            row["load"],
            row["slot_probability"],
            str(row["waited"]),
            str(row["max_in_system"]),
            row["mean_wait_ns"],
            row["pk_mean_wait_ns"] or "none",
            row["busy_fraction"],
        ]
        for row in REPORT["loads"]
    ]

    assert table(LOAD_HEADER) == expected


def test_the_tail_table_matches_the_report():
    expected = [
        [
            row["load"],
            f"p{item['percentile']}",
            str(item["service_ns"]),
            str(item["wait_ns"]),
            str(item["sojourn_ns"]),
        ]
        for row in REPORT["loads"]
        for item in row["percentiles"]
    ]

    assert table(TAIL_HEADER) == expected


def test_the_facts_in_the_text_match_the_report():
    rows = {row["load"]: row for row in REPORT["loads"]}
    text = flat(guide())

    assert f"The mean service time is {rows['0.5']['mean_service_ns']} ns." in text
    assert f"At the load 0.5, {rows['0.5']['waited']} of 400 requests wait." in text
    assert f"{rows['1.1']['waited']} of 400 requests wait, and the wait grows" in text
    p99 = {load: row["percentiles"][-1] for load, row in rows.items()}
    assert p99["0.5"]["sojourn_ns"] > 2 * p99["0.5"]["service_ns"]
    assert p99["0.8"]["sojourn_ns"] > 6 * p99["0.8"]["service_ns"]
    assert f"the p99 sojourn time is {p99['0.8']['sojourn_ns']} ns" in text
    low = rows["0.95"]
    assert 2 * float(low["mean_wait_ns"]) < float(low["pk_mean_wait_ns"])
    assert f"the simulated mean wait is {low['mean_wait_ns']} ns" in text
    assert not any(
        item["is_maximum"] for row in rows.values() for item in row["percentiles"]
    )


def test_the_closed_loop_table_matches_the_report():
    expected = []
    for row in REPORT["loads"]:
        closed = row["closed_loop"]
        tail = closed["percentiles"][-1]
        assert tail["percentile"] == "99"
        expected.append(
            [
                row["load"],
                str(closed["delayed_sends"]),
                str(closed["sent_by_schedule_end"]),
                str(closed["max_send_lag_ns"]),
                str(tail["recorded_ns"]),
                str(tail["corrected_ns"]),
                str(tail["hidden_ns"]),
            ]
        )

    assert table(CLOSED_HEADER) == expected


def test_the_closed_loop_facts_match_the_report():
    text = flat(guide())
    rows = {row["load"]: row for row in REPORT["loads"]}
    late = rows["1.1"]["closed_loop"]["sent_by_schedule_end"]
    near = rows["0.95"]["closed_loop"]["percentiles"][-1]

    assert f"At the load 1.1, only {late} of 400 requests left on schedule." in text
    assert f"the tool records a p99 of {near['recorded_ns']} ns." in text
    assert f"The p99 from the intended send time is {near['corrected_ns']} ns" in text
    assert near["corrected_ns"] > 9 * near["recorded_ns"]
    assert all(
        row["closed_loop"]["delayed_sends"] == row["waited"] for row in REPORT["loads"]
    )
    assert "It is the same count as `Waited`." in text
    assert "not a percentile of the differences" in text


SWEEP_HEADER = "| Load | Most in system | 1 | 2 | 4 | 8 | 16 | 32 |"


def test_the_connection_table_matches_the_report():
    expected = [
        [row["load"], str(row["max_in_system"])]
        + [str(item["hidden_ns"]) for item in row["connections"]]
        for row in REPORT["loads"]
    ]

    assert table(SWEEP_HEADER) == expected


def test_the_connection_facts_match_the_report():
    text = flat(guide())
    rows = {row["load"]: row for row in REPORT["loads"]}
    last = rows["1.1"]["connections"][-1]
    low = {item["connections"]: item for item in rows["0.5"]["connections"]}

    assert low[8]["hidden_ns"] == 0 < low[4]["hidden_ns"]
    assert "At the load 0.5, 8 connections hide nothing." in text
    assert last["connections"] == 32 and last["hidden_ns"] > 0
    assert (
        f"At the load 1.1, 32 connections still hide {last['hidden_ns']} ns at p99."
        in text
    )


FIXED_HEADER = "| Connections | Requests per second | Mean latency | p99 latency |"


def test_the_fixed_concurrency_table_matches_the_report():
    expected = [
        [
            str(row["connections"]),
            row["requests_per_s"],
            row["mean_latency_ns"],
            str(row["latency_ns"]),
        ]
        for row in REPORT["fixed_concurrency"]
    ]

    assert table(FIXED_HEADER) == expected


def test_the_fixed_concurrency_facts_match_the_report():
    text = flat(guide())
    rows = REPORT["fixed_concurrency"]
    (rate,) = {row["requests_per_s"] for row in rows}

    assert f"The throughput is {rate} requests per second at each count." in text
    assert (
        f"With 32 connections, the mean latency is {rows[-1]['mean_latency_ns']} ns"
        in text
    )
    assert "Little's law" in text


def test_the_guide_states_the_lines_that_report_prints():
    lines = summary_lines(REPORT)
    kinds = [line.split()[0] for line in lines]

    assert len(lines) == 3 * len(REPORT["loads"]) + 2
    assert kinds.count("fixed_concurrency") == 1
    assert kinds[-1].startswith("arrivals=")
    assert (
        "It prints three lines for each load, one fixed-concurrency line and "
        "the seal." in flat(guide())
    )


def test_the_rules_section_gives_each_closed_loop_rule():
    rules = flat(guide().split("\n## Rules\n", 1)[1].split("\n## ", 1)[0])

    for key, label in (
        ("closed_loop", "- Closed loop:"),
        ("connections", "- Connections:"),
        ("fixed_concurrency", "- Fixed concurrency:"),
    ):
        assert key in REPORT["rules"], key
        assert label in rules, label
    assert "corrected latency = response time - intended send time" in rules
    assert "request `c` places before" in rules
    assert "sum of the first `i + 1` service times" in rules


def test_the_commands_parse_and_name_real_files():
    text = guide()
    block = text.split("```bash\n", 1)[1].split("```", 1)[0]
    commands = [shlex.split(line) for line in block.replace("\\\n", " ").splitlines()]

    assert len(commands) == 2
    for argv in commands:
        assert argv[:4] == ["PYTHONPATH=src", "python", "-m", "ai_journey.arrivals_cli"]
        args = arrivals_cli.build_parser().parse_args(argv[4:])
        assert (ROOT / args.config).resolve() == PATH
    assert f"`{arrivals_cli.PROG}`" in text


def test_the_guide_names_the_seal_and_the_boundary():
    text = flat(guide())

    assert f"`{REPORT['report_sha256']}`" in text
    for key, value in EVIDENCE_BOUNDARY.items():
        if type(value) is bool:
            assert f"`{key}`" in text, key
    assert "`new_measurement` and `server_ran` are false." in text


def test_the_guide_is_ascii_and_narrow_outside_its_tables():
    text = guide()

    assert text.isascii()
    assert all(
        len(line) <= 82 for line in text.splitlines() if not line.startswith("|")
    )
    assert "/Users/" not in text
    assert re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text) is None
