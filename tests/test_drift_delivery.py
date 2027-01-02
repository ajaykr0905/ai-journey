"""The speed drift section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence. The
guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import drift_cli
from test_drift_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Follow replica speeds that change during the run\n"
PREVIOUS = "\n## Learn the replica speeds from the responses\n"
GUIDE = "docs/speed-drift-lab.md"
COMMAND = "ai-journey-drift"
MODULE = ["PYTHONPATH=src", "python", "-m", drift_cli.__name__]
# Each README sentence that the guide states in the same words.
SAME = (
    "After the change, stale weighted round-robin waits 13.17 to 275.38 times "
    "as long as current expected delay in the 6 rows of `slow-down` and `move`.",
    "Before the change, a smaller alpha gives a shorter mean wait for learned "
    "expected delay and for peak EWMA in each of the 9 rows. After the change, "
    "that is true in 7 of the 9 rows for each of the two policies.",
    "At the load 0.5, learned expected delay sends no request to replica 3 "
    "after it recovers, at each alpha. Its estimate at the end is the estimate "
    "at the change.",
    "Probed expected delay has a shorter mean wait after the change than "
    "learned expected delay in 8 of the 9 rows at each alpha.",
    "Shortest queue waits less after the change than each learned policy, at "
    "each alpha, in each `slow-down` and `recovery` row.",
)


def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def section():
    text = readme()
    assert text.count(HEADING) == 1
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_the_section_follows_the_learned_section_and_ends_before_priority():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    assert following.startswith("Serve interactive and batch requests from one queue\n")


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{drift_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = drift_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    found = guide()

    assert f"The report seal is `{PINNED_SHA256}`." in text
    assert f"`{PINNED_SHA256}`" in found
    assert "at the arrival of request 500 of 1000" in text
    assert "at the arrival of request 500 of 1000" in found
    for statement in SAME:
        assert statement in text, statement
        assert statement in found, statement


def test_the_section_names_the_exit_codes_the_ci_job_and_the_work_of_ajay():
    text = flat(section())

    assert (drift_cli.EXIT_OK, drift_cli.EXIT_REJECTED) == (0, 1)
    assert (drift_cli.EXIT_INVALID, drift_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `drift-contracts` runs the lab tests on Linux without torch, and "
        "it fails when a test skips.",
        "Ajay must still run a real load test in which the speed of a replica "
        "changes during the run. That test must give the time of the change and "
        "the latency percentiles before and after it, for each policy.",
        "It makes no new measurement, and no server ran for it.",
        "Each factor changes one time, at one instant.",
    ):
        assert words in text, words
    assert "](docs/speed-drift-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: speed drift, 1 January 2027\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])
    found = guide()

    assert updated >= "2027-01-01"
    assert progress.count(heading) == 1
    assert progress.index(
        "\n## Engineering milestone: learned replica speeds, 23 December 2026\n"
    ) < progress.index(heading)
    for words in (
        "at the arrival of request 500 of 1000.",
        "It makes no new measurement.",
        "After a replica becomes slow, stale weighted round-robin waits at least "
        "13 times as long as current expected delay.",
        "Before the change, a smaller alpha gives a shorter mean wait for "
        "learned expected delay in each row. After the change, that is not true "
        "in 2 of the 9 rows.",
        "At the load 0.5, learned expected delay sends no request to a replica "
        "after it recovers, so its estimate stays slow.",
        "A probe of each 50th request gives a shorter mean wait after the change "
        "in 8 of the 9 rows at each alpha.",
        "The change is a model with one step at one instant.",
        "A real load test in which the speed of a replica changes during the run "
        "is pending.",
        "](docs/speed-drift-lab.md)",
    ):
        assert words in milestone, words
    for words in (
        "After the change, stale weighted round-robin waits 13.17 to 275.38",
        "After the change, learned expected delay has its shortest mean wait at "
        "the alpha 0.5 in 2 rows.",
        SAME[2],
        SAME[3],
    ):
        assert words in found, words
