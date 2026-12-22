"""The open-loop arrivals section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence or guide
table row. The guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import arrivals_cli
from test_arrivals_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Serve open-loop arrivals with the recorded service times\n"
PREVIOUS = "\n## Read the tail latency of the Day 87 serve-load run\n"
GUIDE = "docs/open-loop-arrivals-lab.md"
COMMAND = "ai-journey-arrivals"
MODULE = ["PYTHONPATH=src", "python", "-m", arrivals_cli.__name__]
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (f"The report seal is `{PINNED_SHA256}`.", f"`{PINNED_SHA256}`"),
    (
        "The mean service time is 993620.9 ns.",
        "The mean service time is 993620.9 ns.",
    ),
    (
        "At the load 0.8, the p99 sojourn time is 11175459 ns. The p99 service time "
        "is 1746167 ns.",
        "| 0.8 | p99 | 1746167 | 10022125 | 11175459 |",
    ),
    (
        "At the load 0.95, the simulated mean wait is 4993858.1 ns. The M/G/1 value "
        "is 11082511.9 ns, so 400 requests do not reach the steady state.",
        "At the load 0.95, the simulated mean wait is 4993858.1 ns, less than half "
        "of the M/G/1 value of 11082511.9 ns.",
        "Thus 400 requests do not measure the steady-state wait at this load.",
    ),
    (
        "At the load 1.1, 399 of 400 requests wait.",
        "399 of 400 requests wait, and the wait grows during the whole run.",
    ),
    (
        "At the load 0.95, a closed-loop sender on the same schedule records a p99 "
        "of 1746167 ns. The p99 from the intended send time is 15913581 ns.",
        "| 0.95 | 374 | 388 | 17029040 | 1746167 | 15913581 | 14167414 |",
    ),
    (
        "With 32 connections, the sender still hides 2484084 ns of the p99 at the "
        "load 1.1.",
        "| 1.1 | 38 | 32586286 | 31146078 | 28575369 | 25118495 | 17667953 | 2484084 |",
    ),
    (
        "A fixed-concurrency test gives 1006.420 requests per second with 1 or 32 "
        "connections. Its mean latency grows from 993620.9 ns to 30544904.8 ns.",
        "| 1 | 1006.420 | 993620.9 | 1746167 |",
        "| 32 | 1006.420 | 30544904.8 | 33031541 |",
    ),
)


def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def section():
    text = readme()
    assert text.count(HEADING) == 1
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_the_section_follows_the_latency_tails_section_and_ends_before_project_1():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    assert text.index(HEADING) < text.index("\n## Project 1 release status\n")
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    # The replica dispatch section comes right after this section.
    assert following.startswith(
        "Send open-loop arrivals to replicas with five dispatch policies\n"
    )


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{arrivals_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = arrivals_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    found = guide()

    for statement, *sources in FIGURES:
        assert statement in text, statement
        for source in sources:
            assert source in found, source


def test_the_section_names_the_exit_codes_the_ci_job_and_the_work_of_ajay():
    text = flat(section())

    assert (arrivals_cli.EXIT_OK, arrivals_cli.EXIT_REJECTED) == (0, 1)
    assert (arrivals_cli.EXIT_INVALID, arrivals_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `arrivals-contracts` runs the lab tests on Linux without torch, and "
        "it fails when a test skips.",
        "Ajay must still run the real Day 87 load test with a request rate, and "
        "give the offered load beside each latency percentile.",
        "It makes no new measurement, and no server ran for it.",
    ):
        assert words in text, words
    assert "](docs/open-loop-arrivals-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: open-loop arrivals, 21 December 2026\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])

    assert updated >= "2026-12-21"
    assert progress.count(heading) == 1
    for words in (
        "It makes no new measurement.",
        "At the load 0.95, 400 requests do not reach the steady state.",
        "A real load test with a request rate is pending.",
        "](docs/open-loop-arrivals-lab.md)",
        "A closed-loop sender on the same schedule records the service time only.",
        "This is coordinated omission.",
        "More connections hide less of the wait.",
        "A fixed-concurrency test sets its own load.",
    ):
        assert words in milestone, words
