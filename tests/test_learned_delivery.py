"""The learned speeds section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence. The
guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import learned_cli
from test_learned_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Learn the replica speeds from the responses\n"
PREVIOUS = "\n## Send open-loop arrivals to replicas of unequal speed\n"
GUIDE = "docs/learned-speeds-lab.md"
COMMAND = "ai-journey-learned"
MODULE = ["PYTHONPATH=src", "python", "-m", learned_cli.__name__]
# Each README sentence that the guide states in the same words.
SAME = (
    "A smaller alpha gives a shorter mean wait for learned expected delay and "
    "for peak EWMA in each of the 12 rows.",
    "At the alpha 1, peak EWMA has the longest mean wait of the three learned "
    "policies in each of the 12 rows.",
    "Shortest queue waits less than each learned policy, at each alpha, in each "
    "of the 12 rows.",
    "At the alpha 0.125, learned expected delay waits less than shortest "
    "expected delay in 8 of the 9 rows with a slow replica.",
    "At the alpha 0.125, learned expected delay has a lower p99 than shortest "
    "queue in each of the 9 rows with a slow replica.",
    "Learned weighted round-robin sends 77, 81 and 87 requests to the slow "
    "replica at the alphas 0.125, 0.5 and 1. Weighted round-robin with the "
    "factor weights sends 77.",
)


def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def section():
    text = readme()
    assert text.count(HEADING) == 1
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_the_section_follows_the_speeds_section_and_ends_before_drift():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    assert following.startswith("Follow replica speeds that change during the run\n")


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{learned_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = learned_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    found = guide()

    assert f"The report seal is `{PINNED_SHA256}`." in text
    assert f"`{PINNED_SHA256}`" in found
    for statement in SAME:
        assert statement in text, statement
        assert statement in found, statement


def test_the_section_names_the_exit_codes_the_ci_job_and_the_work_of_ajay():
    text = flat(section())

    assert (learned_cli.EXIT_OK, learned_cli.EXIT_REJECTED) == (0, 1)
    assert (learned_cli.EXIT_INVALID, learned_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `learned-contracts` runs the lab tests on Linux without torch, "
        "and it fails when a test skips.",
        "Ajay must still run a real load test with a balancer that learns the "
        "replica speeds. That test must give the alpha, the speed and the load "
        "of each replica beside each latency percentile.",
        "It makes no new measurement, and no server ran for it.",
        "The balancer sees each response at its finish, with no delay, and each "
        "replica reports its exact work time.",
    ):
        assert words in text, words
    assert "](docs/learned-speeds-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: learned replica speeds, 23 December 2026\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])
    found = guide()

    assert updated >= "2026-12-23"
    assert progress.count(heading) == 1
    assert progress.index(
        "\n## Engineering milestone: replica speeds, 23 December 2026\n"
    ) < progress.index(heading)
    for words in (
        "It makes no new measurement.",
        "A smaller alpha gives a shorter mean wait for learned expected delay "
        "and for peak EWMA in each row.",
        "Shortest queue waits less than each learned policy in each row.",
        "At the alpha 0.125, learned expected delay waits less than shortest "
        "expected delay in 8 of the 9 rows with a slow replica.",
        "On each fleet with a slow replica, its p99 is lower than that of "
        "shortest queue.",
        "The balancer is a model that sees each response at once.",
        "A real load test with a balancer that learns the replica speeds is "
        "pending.",
        "](docs/learned-speeds-lab.md)",
    ):
        assert words in milestone, words
    for words in SAME[:5]:
        assert words in found, words
