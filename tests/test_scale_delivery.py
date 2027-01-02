"""The autoscaling section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence. The
guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import scale_cli
from test_scale_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Grow and shrink a fleet with a warm-up delay\n"
PREVIOUS = "\n## Stop retries that keep a fleet overloaded\n"
GUIDE = "docs/autoscaling-lab.md"
COMMAND = "ai-journey-scale"
MODULE = ["PYTHONPATH=src", "python", "-m", scale_cli.__name__]
# Each README sentence that the guide states in the same words.
SAME = (
    "The fleet for the mean gets 6 replicas of work on 4 replicas in step "
    "1, so its queue grows for the whole step. Its p99 sojourn time is "
    "120.68 times the p99 of the fleet for the peak.",
    "The fleet for the peak costs 1.99 times the replica-seconds of the "
    "fleet for the mean.",
    "Each of the 12 autoscaled runs costs less than the fleet for the "
    "peak: from 53.3 to 82.2 percent of its replica-seconds.",
    "With no warm-up, `busy-90` has a p99 of 1.31 times the p99 of the "
    "fleet for the peak, for 71.1 percent of its replica-seconds.",
    "From no warm-up to 150 ms, the p99 of `queue-1` goes up 8.32 times, "
    "and the p99 of `busy-90` goes up 37.00 times.",
)


def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def section():
    text = readme()
    assert text.count(HEADING) == 1
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_the_section_follows_the_retry_section_and_ends_before_hedge():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    assert following.startswith("Send a hedged copy after a delay\n")


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{scale_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = scale_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    found = guide()

    assert f"The report seal is `{PINNED_SHA256}`." in text
    assert f"`{PINNED_SHA256}`" in found
    assert (
        "The offered load is 2 replicas of work in step 0, 6 in step 1 and 2 in step 2."
        in text
    )
    assert (
        "The offered load is 2 replicas of work in step 0, 6 in step 1 and 2 in step 2."
        in found
    )
    for statement in SAME:
        assert statement in text, statement
        assert statement in found, statement


def test_the_section_names_the_exit_codes_the_ci_job_and_the_work_of_ajay():
    text = flat(section())

    assert (scale_cli.EXIT_OK, scale_cli.EXIT_REJECTED) == (0, 1)
    assert (scale_cli.EXIT_INVALID, scale_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `scale-contracts` runs the lab tests on Linux without torch, "
        "and it fails when a test skips.",
        "Ajay must still run a real load test with a fleet of servers that "
        "start from cold.",
        "It makes no new measurement, and no server ran for it.",
        "A new replica serves at full speed at the end of a fixed warm-up.",
    ):
        assert words in text, words
    assert "](docs/autoscaling-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: autoscaling, 2 January 2027\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])
    found = guide()

    assert updated >= "2027-01-02"
    assert progress.count(heading) == 1
    assert progress.index(
        "\n## Engineering milestone: retry storms, 2 January 2027\n"
    ) < progress.index(heading)
    for words in (
        "puts a step up and a step down in the offered load of one central " "queue.",
        "It makes no new measurement.",
        "A static fleet for the mean load has a p99 sojourn time of 120.68 "
        "times the p99 of a static fleet for the peak.",
        "The fleet for the peak costs 1.99 times the replica-seconds of the "
        "fleet for the mean.",
        "Each of the 12 autoscaled runs costs 53.3 to 82.2 percent of the "
        "replica-seconds of the fleet for the peak.",
        "A longer warm-up delay gives a higher p99 after the step up: from no "
        "warm-up to 150 ms, the p99 of `busy-90` goes up 37.00 times.",
        "The autoscaler is a model with a fixed warm-up and a signal with no " "delay.",
        "A real load test with a fleet of servers that start from cold is " "pending.",
        "](docs/autoscaling-lab.md)",
    ):
        assert words in milestone, words
    for words in (
        "For `queue-1` and `busy-90`, each longer warm-up gives a higher p99 "
        "after the step up.",
        SAME[0],
        SAME[1],
        SAME[2],
        SAME[4],
    ):
        assert words in found, words
