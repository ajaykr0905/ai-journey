"""Tests that the latency tails guide states what the sealed report holds."""

import re
import shlex
from pathlib import Path

from ai_journey import latency_tails_cli
from ai_journey.latency_tails_config import load_config
from ai_journey.latency_tails_report import (
    EVIDENCE_BOUNDARY,
    sealed_report,
)

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/latency-tails-lab.md"
PATH = ROOT / "config/latency-tails.json"
CONFIG = load_config(PATH)
REPORT = sealed_report(CONFIG, (ROOT / CONFIG.source_path).read_bytes())
TAILS_HEADER = "| Side | Metric | p50 | p50 interval | p90 | p95 | p99 | Maximum |"
GOODPUT_HEADER = "| Side | Met | Requests | Fraction |"
SEGMENT_HEADER = "| Side | Split tokens | Short p50 | Short p90 | Long p50 | Long p90 |"
PLAN_HEADER = (
    "| Percentile | Level | Below the maximum | With an interval | Passes of 8 |"
)


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def table(header):
    """Return the rows under ``header`` as lists of cells, without the rule."""

    lines = guide().splitlines()
    start = lines.index(header) + 2
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def cells(*values):
    return [str(value) for value in values]


def test_the_tails_table_matches_the_report():
    expected = []
    for side in REPORT["sides"]:
        for name, metric in side["metrics"].items():
            rows = {row["percentile"]: row for row in metric["percentiles"]}
            low, high = rows["50"]["interval_ns"]
            expected.append(
                cells(
                    side["side"],
                    name,
                    rows["50"]["value_ns"],
                    f"{low} to {high}",
                    rows["90"]["value_ns"],
                    rows["95"]["value_ns"],
                    rows["99"]["value_ns"],
                    metric["max_ns"],
                )
            )

    assert table(TAILS_HEADER) == expected


def test_the_tails_facts_match_the_report():
    rows = [
        row
        for side in REPORT["sides"]
        for metric in side["metrics"].values()
        for row in metric["percentiles"]
    ]
    text = flat(guide())

    assert all(row["is_maximum"] == (row["percentile"] == "99") for row in rows)
    assert all(
        (row["interval_ns"] is None) == (row["percentile"] != "50") for row in rows
    )
    assert {row["coverage"] for row in rows if row["percentile"] == "50"} == {
        "0.977344"
    }
    assert "with the coverage 0.977344" in text
    assert f"The report has {len(rows)} percentiles." in text
    maxima = sum(row["is_maximum"] for row in rows)
    missing = sum(row["interval_ns"] is None for row in rows)
    assert f"{maxima} of them are the maximum, and {missing} have no interval" in text


def test_the_goodput_table_and_targets_match_the_report():
    expected = [
        cells(
            side["side"],
            side["goodput"]["met"],
            side["goodput"]["requests"],
            side["goodput"]["fraction"],
        )
        for side in REPORT["sides"]
    ]
    text = flat(guide())

    assert table(GOODPUT_HEADER) == expected
    assert f"TTFT target of {CONFIG.slo_ttft_ns} ns" in text
    assert f"TPOT target of {CONFIG.slo_tpot_ns} ns" in text
    assert "They are not a product SLO." in text


def test_the_segment_table_matches_the_report():
    expected = []
    for side in REPORT["sides"]:
        seg = side["segments"]
        expected.append(
            cells(
                side["side"],
                seg["split_tokens"],
                seg["short"]["ttft_p50_ns"],
                seg["short"]["ttft_p90_ns"],
                seg["long"]["ttft_p50_ns"],
                seg["long"]["ttft_p90_ns"],
            )
        )

    assert table(SEGMENT_HEADER) == expected


def test_the_plan_table_matches_the_report():
    expected = [
        cells(
            f"p{row['percentile']}",
            row["level"],
            row["below_maximum"],
            row["with_interval"],
            row["passes"],
        )
        for row in REPORT["plan"]
    ]

    assert table(PLAN_HEADER) == expected
    p99 = next(
        row
        for row in REPORT["plan"]
        if row["percentile"] == "99" and row["level"] == "0.95"
    )
    text = flat(guide())
    assert f"needs {p99['with_interval']} samples per side" in text
    assert f"that is {p99['passes']} timed passes per side" in text
    assert f"send at least {p99['with_interval']} requests" in text


def test_the_commands_parse_and_name_real_files():
    text = guide()
    block = text.split("```bash\n", 1)[1].split("```", 1)[0]
    commands = [shlex.split(line) for line in block.replace("\\\n", " ").splitlines()]
    parser = latency_tails_cli.build_parser()

    assert len(commands) == 3
    for argv in commands:
        assert argv[:4] == [
            "PYTHONPATH=src",
            "python",
            "-m",
            "ai_journey.latency_tails_cli",
        ]
        args = parser.parse_args(argv[4:])
        assert (ROOT / args.config).resolve() == PATH
    assert f"`{latency_tails_cli.PROG}`" in text


def test_the_guide_names_the_seal_and_the_boundary():
    text = flat(guide())

    assert f"`{REPORT['report_sha256']}`" in text
    assert f"`{CONFIG.source_path}`" in text
    for key, value in EVIDENCE_BOUNDARY.items():
        if type(value) is bool:
            assert f"`{key}` is {str(value).lower()}" in text or (
                f"`{key}`" in text and not value
            )


def test_the_guide_is_ascii_and_narrow_outside_its_tables():
    text = guide()

    assert text.isascii()
    assert all(
        len(line) <= 82 for line in text.splitlines() if not line.startswith("|")
    )
    assert "/Users/" not in text
    assert re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text) is None
