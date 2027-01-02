"""The retry storms section of README.md and its PROGRESS milestone.

Each README command of the lab must be a guide command. Each README
sentence with a number must state the value of its guide sentence. The
guide tests hold the guide to the sealed report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import retry_cli
from test_retry_package import PINNED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Stop retries that keep a fleet overloaded\n"
PREVIOUS = "\n## Reject requests above the fleet capacity\n"
GUIDE = "docs/retry-storms-lab.md"
COMMAND = "ai-journey-retry"
MODULE = ["PYTHONPATH=src", "python", "-m", retry_cli.__name__]
# Each README sentence that the guide states in the same words.
SAME = (
    "No retry has the amplification 1.000 at each load, and the fleet "
    "recovers 14.43 ms, 68.43 ms and 156.83 ms after the pulse.",
    "Immediate retry has the amplification 2.280, 3.025 and 3.038. At the "
    "base loads 0.5 and 0.7 the fleet does not recover in the run.",
    "This is the metastable state: the retries alone keep the fleet " "overloaded.",
    "The budget has the amplification 1.042, 1.049 and 1.070, below 1.1 "
    "at each load.",
    "No policy has a higher success rate than no retry in any row.",
)


def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def section():
    text = readme()
    assert text.count(HEADING) == 1
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_the_section_follows_the_shed_section_and_ends_before_scale():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    following = text.split(HEADING, 1)[1].split("\n## ", 1)[1]
    assert following.startswith("Grow and shrink a fleet with a warm-up delay\n")


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{retry_cli.__name__}:main"
    assert [words[0] for words in found] == ["report", "verify"]
    assert sorted(found) == sorted(documented)
    for words in found:
        parsed = retry_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    found = guide()

    assert f"The report seal is `{PINNED_SHA256}`." in text
    assert f"`{PINNED_SHA256}`" in found
    assert "each of the arrivals 1000 to 1059 brings 5 requests" in text
    assert "each of the arrivals 1000 to 1059 brings 5 requests" in found
    for statement in SAME:
        assert statement in text, statement
        assert statement in found, statement


def test_the_section_names_the_exit_codes_the_ci_job_and_the_work_of_ajay():
    text = flat(section())

    assert (retry_cli.EXIT_OK, retry_cli.EXIT_REJECTED) == (0, 1)
    assert (retry_cli.EXIT_INVALID, retry_cli.EXIT_INTERRUPTED) == (2, 130)
    for words in (
        "The commands exit 0 on success, and `verify` exits 1 for a report that "
        "fails verification.",
        "They exit 2 for bad input or a file that the command cannot read.",
        "CI job `retry-contracts` runs the lab tests on Linux without torch, "
        "and it fails when a test skips.",
        "Ajay must still run a real load test with clients that have real "
        "timeouts and retries.",
        "It makes no new measurement, and no server ran for it.",
        "The replicas have no cancel, and a retry does the same work as its "
        "first try.",
    ):
        assert words in text, words
    assert "](docs/retry-storms-lab.md)" in section()


def test_the_progress_milestone_keeps_the_real_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    heading = "\n## Engineering milestone: retry storms, 2 January 2027\n"
    milestone = flat(progress.split(heading, 1)[1].split("\n## ", 1)[0])
    found = guide()

    assert updated >= "2027-01-02"
    assert progress.count(heading) == 1
    assert progress.index(
        "\n## Engineering milestone: load shedding, 2 January 2027\n"
    ) < progress.index(heading)
    for words in (
        "In a pulse, each of the arrivals 1000 to 1059 brings 5 requests.",
        "It makes no new measurement.",
        "With no retry, the fleet recovers 14.43 ms, 68.43 ms and 156.83 ms "
        "after the pulse.",
        "With immediate retry or backoff at the base loads 0.5 and 0.7, the "
        "fleet does not recover in the run.",
        "This is a metastable state: the retries alone keep the fleet " "overloaded.",
        "A retry budget keeps the amplification below 1.1 at each load, and "
        "the fleet recovers.",
        "No policy has a higher success rate than no retry in any row.",
        "The replicas are a model with no cancel.",
        "A real load test with clients that have real timeouts and retries is "
        "pending.",
        "](docs/retry-storms-lab.md)",
    ):
        assert words in milestone, words
    for words in (
        "Backoff has the numbers of immediate retry at the base loads 0.5 and " "0.7.",
        "The budget has the amplification 1.042, 1.049 and 1.070, below 1.1 "
        "at each load. The fleet recovers after 65.32 ms, 144.30 ms and "
        "342.97 ms.",
        "The replicas have no cancel.",
        SAME[0],
        SAME[1],
        SAME[2],
        SAME[4],
    ):
        assert words in found, words
