"""The load shedding section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence. The
guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import shed_cli
from test_shed_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Reject requests above the fleet capacity\n"
PREVIOUS = "\n## Serve interactive and batch requests from one queue\n"
GUIDE = "docs/load-shedding-lab.md"
COMMAND = "ai-journey-shed"
MODULE = ["PYTHONPATH=src", "python", "-m", shed_cli.__name__]
# Each README sentence that the guide states in the same words.
SAME = (
    "At 1.3, the p99 sojourn time is more than 20 times the SLO, and the "
    "goodput is about 5% of the goodput at 0.9.",
    "With the bound 4, the p99 sojourn time stays below 5.4 ms at each " "load.",
    "The global limit 8 rejects 33% of the requests at 1.3, more than "
    "each bounded queue.",
    "The wait limit keeps each admitted sojourn below 5.75 ms at each " "load.",
    "In this run the bounded queue with the bound 4 gets the highest "
    "goodput at 1.3, 3902.8 per second.",
)


def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def section():
    text = readme()
    assert text.count(HEADING) == 1
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_the_section_follows_the_priority_section_and_ends_before_retry():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    assert following.startswith("Stop retries that keep a fleet overloaded\n")


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{shed_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = shed_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    found = guide()

    assert f"The report seal is `{PINNED_SHA256}`." in text
    assert f"`{PINNED_SHA256}`" in found
    assert "a fleet of four equal replicas at offered loads from 0.7 to 1.3" in text
    assert "a fleet of four equal replicas at offered loads from 0.7 to 1.3" in found
    for statement in SAME:
        assert statement in text, statement
        assert statement in found, statement


def test_the_section_names_the_exit_codes_the_ci_job_and_the_work_of_ajay():
    text = flat(section())

    assert (shed_cli.EXIT_OK, shed_cli.EXIT_REJECTED) == (0, 1)
    assert (shed_cli.EXIT_INVALID, shed_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `shed-contracts` runs the lab tests on Linux without torch, "
        "and it fails when a test skips.",
        "Ajay must still run a real load test with a server fleet that runs "
        "with a real admission limit.",
        "It makes no new measurement, and no server ran for it.",
        "A rejected request gets no retry, and a reject costs no time.",
    ):
        assert words in text, words
    assert "](docs/load-shedding-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: load shedding, 2 January 2027\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])
    found = guide()

    assert updated >= "2027-01-02"
    assert progress.count(heading) == 1
    assert progress.index(
        "\n## Engineering milestone: priority classes, 2 January 2027\n"
    ) < progress.index(heading)
    for words in (
        "a fleet of four equal replicas at offered loads from 0.7 to 1.3.",
        "It makes no new measurement.",
        "A fleet that admits all requests collapses above a load of 1. At "
        "1.3, its goodput is about 5% of the goodput at 0.9.",
        "A bounded queue with the bound 4 keeps the p99 sojourn time below "
        "5.4 ms at each load.",
        "At 1.3, it rejects 22% of the requests and gets the highest goodput, "
        "3902.8 per second.",
        "The wait limit keeps each admitted sojourn below 5.75 ms.",
        "The fleet is a model in which a rejected request gets no retry.",
        "A real load test with a real admission limit above the fleet "
        "capacity is pending.",
        "](docs/load-shedding-lab.md)",
    ):
        assert words in milestone, words
    for words in (
        "The price is the reject rate: 22% of the requests at 1.3.",
        "A rejected request gets no retry.",
        SAME[0],
        SAME[1],
        SAME[3],
        SAME[4],
    ):
        assert words in found, words
