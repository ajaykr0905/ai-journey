"""The hedged requests section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence. The
guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import hedge_cli
from test_hedge_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Send a hedged copy after a delay\n"
PREVIOUS = "\n## Grow and shrink a fleet with a warm-up delay\n"
GUIDE = "docs/hedged-requests-lab.md"
COMMAND = "ai-journey-hedge"
MODULE = ["PYTHONPATH=src", "python", "-m", hedge_cli.__name__]
# Each README sentence that the guide states in the same words.
SAME = (
    "With `cancel`, each delay cuts the p99 of each row.",
    "The largest cut is on 1-1-1-4 at the load 0.8: the p50 delay takes "
    "the p99 from 34556500 ns to 10684629 ns.",
    "With `cancel`, the extra work is at most 0.1715, on 1-1-1-1 at the "
    "load 0.5 with the p50 delay.",
    "With `no-cancel`, the p50 delay makes the p99 of each row longer. On "
    "1-1-1-1 at the load 0.8, the p99 goes from 11189876 ns to 182047585 "
    "ns.",
)


def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def section():
    text = readme()
    assert text.count(HEADING) == 1
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_the_section_follows_the_scale_section_and_ends_before_project_1():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    assert following.startswith("Project 1 release status\n")


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{hedge_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = hedge_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    found = guide()

    assert f"The report seal is `{PINNED_SHA256}`." in text
    assert f"`{PINNED_SHA256}`" in found
    assert "the four fleets of the replica speeds lab" in text
    assert "the four fleets of the replica speeds lab" in found
    for statement in SAME:
        assert statement in text, statement
        assert statement in found, statement


def test_the_section_names_the_exit_codes_the_ci_job_and_the_work_of_ajay():
    text = flat(section())

    assert (hedge_cli.EXIT_OK, hedge_cli.EXIT_REJECTED) == (0, 1)
    assert (hedge_cli.EXIT_INVALID, hedge_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `hedge-contracts` runs the lab tests on Linux without torch, "
        "and it fails when a test skips.",
        "Ajay must still run a real load test with real replicas and a real "
        "cancel path. That test must give the measured p99 and busy time for "
        "each delay and mode.",
        "It makes no new measurement, and no server ran for it.",
        "A cancel stops the other copy at once and costs nothing.",
    ):
        assert words in text, words
    assert "](docs/hedged-requests-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: hedged requests, 2 January 2027\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])
    found = guide()

    assert updated >= "2027-01-02"
    assert progress.count(heading) == 1
    assert progress.index(
        "\n## Engineering milestone: autoscaling, 2 January 2027\n"
    ) < progress.index(heading)
    for words in (
        "It uses the four fleets of the replica speeds lab and makes no new "
        "measurement.",
        "With `cancel`, each delay cuts the p99 of each row, and the extra "
        "work is at most 0.1715.",
        "On 1-1-1-4 at the load 0.8, the p50 delay takes the p99 from "
        "34556500 ns to 10684629 ns.",
        "With `no-cancel`, the p50 delay makes the p99 of each row longer. At "
        "the loads 0.8 and 0.95, its extra work is more than the capacity of "
        "the fleet.",
        "The hedge is a model in which a cancel stops the other copy at once "
        "and costs nothing.",
        "A real load test with real replicas and a real cancel path is " "pending.",
        "](docs/hedged-requests-lab.md)",
    ):
        assert words in milestone, words
    for words in (
        "At the loads 0.8 and 0.95, that work is more than the capacity of "
        "the fleet.",
        "A cancel stops the other copy at once and costs nothing.",
        SAME[0],
        SAME[1],
        SAME[2],
        SAME[3],
    ):
        assert words in found, words
