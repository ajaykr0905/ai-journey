import json
import re
import shlex
from fractions import Fraction
from pathlib import Path

from ai_journey import gloo_cli
from ai_journey.gloo_config import load_config, ring_segments
from ai_journey.gloo_launch import REFUSED_VARIABLES, REMOVED_VARIABLES
from ai_journey.gloo_report import MEASUREMENT_BOUNDARY
from test_gloo_recorded import RECORDED_REPORT_JSON

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "gloo-allreduce-lab.md"
COMMAND = ["python", "-m", "ai_journey.gloo_cli"]
PINNED = "config/day-83-gloo-allreduce.json"
UNITS = {"KiB": 1 << 10, "MiB": 1 << 20}


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def documented(text):
    found = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        for line in block.splitlines():
            words = shlex.split(line)
            if words[: len(COMMAND)] == COMMAND:
                found.append(words[len(COMMAND) :])
    return found


def timing_tables(text):
    """Yield (ranks, rows) for each table of the pinned run."""

    pattern = r"(\d) ranks\. Load averages .*?\n\n(\|.*?)\n\n"
    for ranks, table in re.findall(pattern, text, flags=re.DOTALL):
        rows = [line.split("|")[1:-1] for line in table.splitlines()[2:]]
        yield int(ranks), [[cell.strip() for cell in row] for row in rows]


def test_the_documented_commands_parse_and_use_the_pinned_config():
    run, verify = (
        gloo_cli.build_parser().parse_args(argv) for argv in documented(guide())
    )

    assert (run.command, verify.command) == ("run", "verify")
    assert str(run.config) == str(verify.config) == PINNED
    assert verify.report == run.output
    load_config(ROOT / PINNED)
    assert f"the program name `{gloo_cli.PROG}`" in flat(guide())


def test_the_guide_states_the_exit_codes_settings_and_prefixes():
    text = flat(guide())

    for phrase in (
        "- 0: the command succeeded.",
        "- 3: this host cannot run `torch.distributed` with gloo",
        "`gloo_allreduce_measurement=`",
        "`gloo_allreduce_synthetic_timing=`",
        "| `GLOO_SOCKET_IFNAME=lo` | the start fails in `gloo/transport/uv/device.cc`",
        '| `GLOO_DEVICE_TRANSPORT=TCP` | the start fails: "unsupported gloo device" |',
    ):
        assert phrase in text
    for name in (*REMOVED_VARIABLES, *REFUSED_VARIABLES):
        assert f"`{name}`" in text


def test_every_row_of_the_pinned_tables_is_consistent():
    config = load_config(ROOT / PINNED)
    tables = list(timing_tables(guide()))

    assert [ranks for ranks, _ in tables] == list(config.launch.world_sizes)
    for ranks, rows in tables:
        sizes = [int(cell.split()[0]) * UNITS[cell.split()[1]] for cell, *_ in rows]
        assert sizes == list(config.benchmark.sizes())
        for nbytes, (_, median, iqr, algbw, busbw, segments) in zip(sizes, rows):
            median_ns = Fraction(median) * 1000
            factor = Fraction(2 * (ranks - 1), ranks)
            # Each cell is rounded, so allow half a unit of its last digit.
            assert abs(nbytes / median_ns - Fraction(algbw)) <= Fraction(1, 1000)
            assert abs(nbytes / median_ns * factor - Fraction(busbw)) <= Fraction(
                1, 1000
            )
            assert Fraction(iqr) >= 0
            assert int(segments) == ring_segments(nbytes, ranks, 1 << 20)["segments"]


def test_the_guide_describes_the_recorded_report_of_the_test_suite():
    text = flat(guide())
    report = json.loads(RECORDED_REPORT_JSON)
    two = report["worlds"][0]["fit"]
    before = ", ".join(f"{value:.2f}" for value in report["host_load"]["before"])
    after = ", ".join(f"{value:.2f}" for value in report["host_load"]["after"])

    assert "a short run at 10:29 IST on 2026-11-27 under the timing lock" in text
    assert f"load averages of {before.replace(', 6.04', ' and 6.04')}" in text
    assert f"before the run, and {after.replace(', 6.05', ' and 6.05')} after" in text
    assert f"held within {two['max_relative_residual'] * 100:.1f}%" in text
    assert report["worlds"][1]["fit"]["ring_link_gb_per_second"] is None


def test_the_guide_names_every_declared_source():
    text = guide()
    config = load_config(ROOT / PINNED)

    for source in config.sources:
        assert source.url in text
        assert source.read_on == "2026-11-27"


def test_the_guide_names_the_main_commit_of_the_pinned_run():
    # A CI checkout has one commit and no history, so this test pins the text
    # that read-only git and GitHub API checks of the two commits gave.
    text = flat(guide())

    for phrase in (
        "The run log names commit `d6abe0fe`, the state of the lab branch at the "
        "time of the run.",
        "so the lab branch does not hold `d6abe0fe` now.",
        "Main and GitHub do not hold `d6abe0fe`.",
        "On main, commit `1b0122bc` from pull request #118 has the same subject "
        "and author time.",
        "Its tree is different, because it holds the review fixes on a later base.",
        "No commit on main has the tree of `d6abe0fe`.",
    ):
        assert phrase in text, phrase
    assert "the state of this branch" not in text


def test_the_guide_keeps_the_boundary_and_the_learner_work_honest():
    text = flat(guide())

    for phrase in (
        "Ajay must still watch Lecture 17 and the NCCL talk.",
        "Ajay must still run nccl-tests on a rented multi-GPU host",
        "these numbers say nothing about GPU interconnects.",
        "That run checks correctness only.",
        "this guide states none of its times.",
        "No test depends on the platform name or the macOS version of the host.",
        "CI run 47670874153 on commit `09ad4e7d` passed that job on 2026-12-06.",
    ):
        assert phrase in text
    assert all(MEASUREMENT_BOUNDARY[key] is False for key in ("nccl_used", "gpu_used"))
    for claim in ("NCCL ran", "ran on an NVIDIA", "measured NVLink", "multi-node run"):
        assert claim not in text
    assert ";" not in re.sub(r"```.*?```|`[^`]*`", "", guide(), flags=re.DOTALL)
