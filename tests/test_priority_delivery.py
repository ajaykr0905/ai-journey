"""The priority classes section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence. The
guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import priority_cli
from test_priority_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Serve interactive and batch requests from one queue\n"
PREVIOUS = "\n## Follow replica speeds that change during the run\n"
GUIDE = "docs/priority-classes-lab.md"
COMMAND = "ai-journey-priority"
MODULE = ["PYTHONPATH=src", "python", "-m", priority_cli.__name__]
# Each README sentence that the guide states in the same words.
SAME = (
    "In each of the 9 rows, strict priority gives the interactive class a "
    "shorter mean wait than FIFO. In each row, it gives the batch class a "
    "longer mean wait.",
    "At the load 0.95 and the share 80, the strict batch p99 wait is 22647660 "
    "ns. The FIFO value is 5326749 ns, so strict priority waits 4.25 times as "
    "long.",
    "The longest batch wait goes from 23577125 ns with strict priority to "
    "4739504 ns with the weight 2.",
    "The law holds in each of the 9 rows. The spread goes from 0.0028 to 0.0247.",
)


def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def section():
    text = readme()
    assert text.count(HEADING) == 1
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_the_section_follows_the_drift_section_and_ends_before_shed():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    assert following.startswith("Reject requests above the fleet capacity\n")


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{priority_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = priority_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    found = guide()

    assert f"The report seal is `{PINNED_SHA256}`." in text
    assert f"`{PINNED_SHA256}`" in found
    assert "one central queue in front of four identical replicas" in text
    assert "one central queue in front of four identical replicas" in found
    for statement in SAME:
        assert statement in text, statement
        assert statement in found, statement


def test_the_section_names_the_exit_codes_the_ci_job_and_the_work_of_ajay():
    text = flat(section())

    assert (priority_cli.EXIT_OK, priority_cli.EXIT_REJECTED) == (0, 1)
    assert (priority_cli.EXIT_INVALID, priority_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `priority-contracts` runs the lab tests on Linux without torch, "
        "and it fails when a test skips.",
        "Ajay must still run a real load test with a server that accepts a class "
        "with each request. That test must give the queue wait of each request "
        "from the server log, for each class, share and load.",
        "It makes no new measurement, and no server ran for it.",
        "The class of a request does not change its service time.",
    ):
        assert words in text, words
    assert "](docs/priority-classes-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: priority classes, 2 January 2027\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])
    found = guide()

    assert updated >= "2027-01-02"
    assert progress.count(heading) == 1
    assert progress.index(
        "\n## Engineering milestone: speed drift, 1 January 2027\n"
    ) < progress.index(heading)
    for words in (
        "one central queue in front of four identical replicas.",
        "It makes no new measurement.",
        "In each of the 9 rows, strict priority gives the interactive class a "
        "shorter mean wait than FIFO. It gives the batch class a longer mean wait.",
        "At the load 0.95 and the share 80, the strict batch p99 wait is 4.25 "
        "times the FIFO value.",
        "the weight 2 cuts the longest batch wait from 23577125 ns to 4739504 ns.",
        "The conservation law holds in each of the 9 rows.",
        "The queue is a model in which the class of a request does not change "
        "its service time.",
        "A real load test with a server that accepts a class with each request "
        "is pending.",
        "](docs/priority-classes-lab.md)",
    ):
        assert words in milestone, words
    for words in (
        "so strict priority waits 4.25 times as long.",
        "The class does not change the service time of the request.",
        SAME[0],
        SAME[2],
        SAME[3],
    ):
        assert words in found, words
