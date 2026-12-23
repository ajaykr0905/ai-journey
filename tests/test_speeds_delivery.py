"""The replica speeds section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence or guide
table row. The guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import speeds_cli
from test_radix_cache_delivery import commands, flat
from test_speeds_package import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Send open-loop arrivals to replicas of unequal speed\n"
PREVIOUS = "\n## Send open-loop arrivals to replicas with five dispatch policies\n"
GUIDE = "docs/replica-speeds-lab.md"
COMMAND = "ai-journey-speeds"
MODULE = ["PYTHONPATH=src", "python", "-m", speeds_cli.__name__]
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (f"The report seal is `{PINNED_SHA256}`.", f"`{PINNED_SHA256}`"),
    (
        "Each replica has a slowdown factor of 1, 2 or 4. A replica with the "
        "factor `f` serves a request in `f` times its service time.",
        "Each replica has a slowdown factor of 1, 2 or 4. A replica with the "
        "factor `f` serves a request in `f` times its service time.",
    ),
    (
        "On the fleet 1-1-1-1, each policy that knows the speeds gives the run "
        "of its blind form.",
        "On the fleet 1-1-1-1, each policy that knows the speeds gives the run "
        "of its blind form.",
    ),
    (
        "The equal split puts a replica at a load of 1 or more in 7 of the 12 "
        "rows. In those rows, random and round-robin wait at least 3.7 times as "
        "long as weighted random.",
        "The equal split puts a replica at a load of 1 or more in 7 of the 12 " "rows.",
        "random and round-robin wait at least 3.7 times as long as weighted " "random.",
    ),
    (
        "On the fleet 1-1-1-4 at the load 0.5, random waits 36561574.0 ns on "
        "average, and weighted random waits 640496.9 ns.",
        "On the fleet 1-1-1-4 at the load 0.5, random waits 36561574.0 ns on "
        "average, and weighted random waits 640496.9 ns.",
    ),
    (
        "Least work has the least mean wait in each of the 12 rows.",
        "Least work has the least mean wait in each of the 12 rows.",
    ),
    (
        "Least work has the least mean sojourn time in 9 rows. Earliest finish "
        "has it in the other 3 rows, at the load 0.5 on each fleet with a slow "
        "replica.",
        "Least work has the least mean sojourn time in 9 rows. Earliest finish "
        "has it in the other 3 rows, at the load 0.5 on each fleet with a slow "
        "replica.",
    ),
    (
        "Shortest expected delay has a lower p99 than shortest queue in each of "
        "the 9 rows with a slow replica, and its mean wait is longer in each of "
        "them.",
        "Shortest expected delay has a lower p99 than shortest queue in each of "
        "the 9 rows with a slow replica, and its mean wait is longer in each of "
        "them.",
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


def test_the_section_follows_the_dispatch_section_and_ends_before_learned():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    assert following.startswith("Learn the replica speeds from the responses\n")


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{speeds_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = speeds_cli.build_parser().parse_args(words)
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

    assert (speeds_cli.EXIT_OK, speeds_cli.EXIT_REJECTED) == (0, 1)
    assert (speeds_cli.EXIT_INVALID, speeds_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `speeds-contracts` runs the lab tests on Linux without torch, and "
        "it fails when a test skips.",
        "Ajay must still run a real load test with replicas of unequal speed "
        "behind a load balancer. That test must give the speed and the load of "
        "each replica beside each latency percentile.",
        "It makes no new measurement, and no server ran for it.",
        "A real slow replica does not slow down each request by one fixed factor.",
    ):
        assert words in text, words
    assert "](docs/replica-speeds-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: replica speeds, 23 December 2026\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])
    found = guide()

    assert updated >= "2026-12-23"
    assert progress.count(heading) == 1
    assert progress.index(
        "\n## Engineering milestone: replica dispatch, 22 December 2026\n"
    ) < progress.index(heading)
    for words in (
        "It makes no new measurement.",
        "On the fleet 1-1-1-1, each policy that knows the speeds gives the run "
        "of its blind form.",
        "The equal split puts a slow replica at a load of 1 or more in 7 of the "
        "12 rows.",
        "random and round-robin wait at least 3.7 times as long as weighted " "random.",
        "Least work has the least mean wait in each row.",
        "Shortest expected delay has a lower p99 than shortest queue on each "
        "fleet with a slow replica, but a longer mean wait.",
        "The factors are a model.",
        "A real load test with replicas of unequal speed is pending.",
        "](docs/replica-speeds-lab.md)",
    ):
        assert words in milestone, words
    for words in (
        "On the fleet 1-1-1-1, each policy that knows the speeds gives the run "
        "of its blind form.",
        "The equal split puts a replica at a load of 1 or more in 7 of the 12 " "rows.",
        "Least work has the least mean wait in each of the 12 rows.",
        "Shortest expected delay has a lower p99 than shortest queue in each of "
        "the 9 rows with a slow replica, and its mean wait is longer in each of "
        "them.",
    ):
        assert words in found, words
