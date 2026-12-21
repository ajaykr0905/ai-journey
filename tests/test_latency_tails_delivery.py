"""The latency tails section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence. The
guide tests hold the guide to the sealed report. The section must keep the
real load test as work for Ajay.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import latency_tails_cli
from test_latency_tails_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Read the tail latency of the Day 87 serve-load run\n"
PREVIOUS = (
    "\n## Check the inference platform release and count the first 90 days in git\n"
)
GUIDE = "docs/latency-tails-lab.md"
COMMAND = "ai-journey-latency-tails"
MODULE = ["PYTHONPATH=src", "python", "-m", latency_tails_cli.__name__]
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (
        f"The report seal is `{PINNED_SHA256}`.",
        f"`{PINNED_SHA256}`",
    ),
    (
        "Each p99 is the maximum. With 24 samples, the nearest rank of the p99 is "
        "sample 24.",
        "Each p99 is the maximum. With 24 samples, the nearest rank of the p99 is "
        "sample 24.",
    ),
    (
        "The report has 72 percentiles. 18 of them are the maximum, and 54 have no "
        "interval.",
        "The report has 72 percentiles. 18 of them are the maximum, and 54 have no "
        "interval.",
    ),
    (
        "On `cpu-batch-1`, 18 of 24 requests meet both targets.",
        "| cpu-batch-1 | 18 | 24 | 0.750000 |",
    ),
    (
        "On `cpu-batch-2`, 9 of 24 meet them.",
        "| cpu-batch-2 | 9 | 24 | 0.375000 |",
    ),
    (
        "No request on `cpu-batch-4` or on the Apple GPU meets them.",
        "| cpu-batch-4 | 0 | 24 | 0.000000 |",
        "| mps-batch-1 | 0 | 24 | 0.000000 |",
        "| mps-batch-2 | 0 | 24 | 0.000000 |",
        "| mps-batch-4 | 0 | 24 | 0.000000 |",
    ),
    (
        "A p99 with an interval at the level 0.95 needs 368 samples per side. At "
        "eight requests a pass, that is 46 timed passes per side, not 3.",
        "A p99 with an interval at the level 0.95 needs 368 samples per side. The "
        "Day 87 run has 24. At eight requests a pass, that is 46 timed passes per "
        "side, not 3.",
    ),
    (
        "They are not a product SLO.",
        "They are not a product SLO.",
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


def test_the_section_follows_the_day_90_section_and_ends_before_project_1():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    assert text.index(HEADING) < text.index("\n## Project 1 release status\n")
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    # The open-loop arrivals section comes right after this section.
    assert following.startswith(
        "Serve open-loop arrivals with the recorded service times\n"
    )


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert (
        scripts["project"]["scripts"][COMMAND] == f"{latency_tails_cli.__name__}:main"
    )
    assert [words[0] for words in found] == ["report", "plan", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = latency_tails_cli.build_parser().parse_args(words)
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

    assert (latency_tails_cli.EXIT_OK, latency_tails_cli.EXIT_REJECTED) == (0, 1)
    assert latency_tails_cli.EXIT_INVALID == 2
    assert latency_tails_cli.EXIT_INTERRUPTED == 130
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "They exit 130 after an interrupt.",
        "CI job `latency-tails-contracts` runs the lab tests on Linux without "
        "torch, and it fails when a test skips.",
        "Ajay must still run the real Day 87 load test with at least 368 requests "
        "at each concurrency, and keep the per-request latencies.",
        "It makes no new measurement.",
    ):
        assert words in text, words
    assert "](docs/latency-tails-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = (
        "\n## Engineering milestone: tail latency of the Day 87 run, 10 December 2026\n"
    )
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])

    assert updated >= "2026-12-10"
    assert progress.count(heading) == 1
    for words in (
        "makes no new measurement",
        "Each p99 of the run is the maximum of 24 samples.",
        "needs 368 samples per side.",
        "The real Day 87 load test with at least 368 requests at each concurrency "
        "is pending.",
        "](docs/latency-tails-lab.md)",
    ):
        assert words in milestone, words
