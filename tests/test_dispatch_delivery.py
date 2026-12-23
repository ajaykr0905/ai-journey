"""The replica dispatch section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence or guide
table row. The guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import dispatch_cli
from test_dispatch_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Send open-loop arrivals to replicas with five dispatch policies\n"
PREVIOUS = "\n## Serve open-loop arrivals with the recorded service times\n"
GUIDE = "docs/replica-dispatch-lab.md"
COMMAND = "ai-journey-dispatch"
MODULE = ["PYTHONPATH=src", "python", "-m", dispatch_cli.__name__]
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (f"The report seal is `{PINNED_SHA256}`.", f"`{PINNED_SHA256}`"),
    (
        "Each request gets a seeded draw of the 24 recorded samples. The samples "
        "have a mean of 992399.3 ns.",
        "The 24 samples have a mean of 992399.3 ns",
    ),
    (
        "In each of the 12 rows, the least-work policy gives each request the "
        "wait of the central queue.",
        "In each of the 12 rows, the least-work policy gives each request the "
        "wait of the central queue.",
    ),
    (
        "With 8 replicas at the load 0.8, the random split waits 2194722.0 ns on "
        "average, and the central queue waits 208370.0 ns.",
        "With 8 replicas at the load 0.8, the random split waits 2194722.0 ns on "
        "average, and the central queue waits 208370.0 ns.",
    ),
    (
        "At the loads 0.5 and 0.8 with 4 or 8 replicas, round-robin waits less "
        "than two choices. At the load 0.95, two choices waits less.",
        "At the loads 0.5 and 0.8 with 4 or 8 replicas, round-robin waits less "
        "than two choices. At the load 0.95, two choices waits less.",
    ),
    (
        "At 4 replicas and the load 0.8, the central queue waits 439701.5 ns. The "
        "Allen-Cunneen approximation gives 434174.8 ns.",
        "At 4 replicas and the load 0.8, the central queue waits 439701.5 ns. The "
        "Allen-Cunneen value is 434174.8 ns.",
    ),
    (
        "With 8 replicas at the load 0.95, the random split gives a p99 sojourn "
        "time of 25825625 ns, and least work gives 3973871 ns.",
        "With 8 replicas at the load 0.95, the random split gives a p99 of "
        "25825625 ns, and least work gives 3973871 ns.",
        "| 8 | 0.95 | 25825625 | 8342082 | 4932918 | 6347873 | 3973871 | 3973871 |",
    ),
    (
        "With the read period 10000000 ns, stale shortest queue waits more than "
        "random in each of the 9 rows with two or more replicas.",
        "With the read period 10000000 ns, stale shortest queue waits more than "
        "random in each of the 9 rows.",
    ),
    (
        "At 8 replicas and the load 0.8 with that read period, stale shortest "
        "queue waits 26310544.0 ns on average. Counted shortest queue adds the "
        "requests that it sent since the read, and it waits 385397.2 ns.",
        "| 8 | 0.8 | 10000000 | 26310544.0 | 2465187.6 | 26310544.0 | 385397.2 | "
        "787002.6 |",
    ),
    (
        "Stale shortest queue sends up to 102 requests of one period to one "
        "replica. The largest herd of counted shortest queue is 15 or less.",
        "shortest queue sends 102 requests of one period to one replica.",
        "The largest herd of counted shortest queue is 15 or less in each line.",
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


def test_the_section_follows_the_arrivals_section_before_the_speeds_section():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    assert following.startswith(
        "Send open-loop arrivals to replicas of unequal speed\n"
    )


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{dispatch_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = dispatch_cli.build_parser().parse_args(words)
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

    assert (dispatch_cli.EXIT_OK, dispatch_cli.EXIT_REJECTED) == (0, 1)
    assert (dispatch_cli.EXIT_INVALID, dispatch_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `dispatch-contracts` runs the lab tests on Linux without torch, and "
        "it fails when a test skips.",
        "Ajay must still run a real load test with several replicas behind a load "
        "balancer. That test must give the load of each replica beside each "
        "latency percentile.",
        "It makes no new measurement, and no server ran for it.",
        "The stale board reads at fixed periods with no delay, and a real load "
        "balancer reads at other times.",
    ):
        assert words in text, words
    assert "sees the replica state late" not in text
    assert "](docs/replica-dispatch-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: replica dispatch, 22 December 2026\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])
    found = guide()

    assert updated >= "2026-12-22"
    assert progress.count(heading) == 1
    assert progress.index(
        "\n## Engineering milestone: open-loop arrivals, 21 December 2026\n"
    ) < progress.index(heading)
    for words in (
        "It makes no new measurement.",
        "With one replica, each policy gives the same queue.",
        "In each row, the least-work policy gives each request the wait of the "
        "central queue.",
        "The random split keeps the M/G/1 wait of one replica as the replica "
        "count grows.",
        "round-robin waits less than two choices below the load 0.95.",
        "Near full load, 1000 requests do not reach the steady state.",
        "A real load test with several replicas behind a load balancer is pending.",
        "](docs/replica-dispatch-lab.md)",
        "With the 10000000 ns period, stale shortest queue waits more than random "
        "in each row with two or more replicas.",
        "keeps the largest herd at 15 or less.",
        "The board is a model with no read delay.",
        "A test that reads real replicas at real times is pending.",
    ):
        assert words in milestone, words
    for words in (
        "With the read period 10000000 ns, stale shortest queue waits more than "
        "random in each of the 9 rows.",
        "The largest herd of counted shortest queue is 15 or less in each line.",
    ):
        assert words in found, words
    for words in (
        "With one replica, each policy gives the same queue.",
        "The random split does not gain from more replicas.",
        "At the load 0.95, 1000 requests do not reach the steady state.",
    ):
        assert words in found, words
