"""The ledger half of the Day 90 README section.

Each README command of the ledger must be a guide command. Each README
sentence with a number must state the value of its guide sentence or of the
ledger output in the guide. The guide tests hold the guide to the sealed
report. The section must name the work that the ledger leaves to Ajay.
"""

import tomllib
from pathlib import Path

from ai_journey import retro_cli
from test_platform_release_delivery import section
from test_radix_cache_delivery import commands, flat
from test_retro_package import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
GUIDE = "docs/retrospective-90-days.md"
COMMAND = "ai-journey-retro"
MODULE = ["PYTHONPATH=src", "python", "-m", retro_cli.__name__]
PINNED = "09ad4e7de876e46b344bdaca42de73d5e693c2ef"
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (
        f"The pinned commit is `{PINNED}`. It is the merge of pull request #122 "
        "for Day 89.",
        f"The pinned commit is `{PINNED}`. It is the merge of pull request #122 "
        "for Day 89.",
    ),
    (
        f"The ledger seal is `{PINNED_SHA256}`.",
        f"retro_ledger={PINNED_SHA256}",
        f"retro_verified={PINNED_SHA256}",
    ),
    (
        "The pinned history holds 2388 commits. 2214 commits are not merges, and "
        "174 commits are merges.",
        "The pinned history holds 2388 commits. 2214 commits are not merges, and "
        "174 commits are merges.",
    ),
    (
        "19 of Days 1 to 90 have no commit on their date.",
        "19 of Days 1 to 90 have no commit on their date.",
    ),
    (
        "13 of Days 71 to 89 reached main after their date.",
        "13 of Days 71 to 89 reached main after their date.",
    ),
    (
        'The README of the pinned commit holds 18 sentences that start with "Ajay '
        'must still". They fall in 8 sections.',
        'The README of the pinned commit holds 18 sentences that start with "Ajay '
        'must still". They fall in 8 sections.',
    ),
)
# Each README statement of the exit codes and the boundary, then its guide text.
RULES = (
    (
        "They exit 3 when git is missing, or the clone lacks the pinned commit or "
        "cuts its history.",
        "- 3: git is missing, the config is outside a git repository, or the clone "
        "lacks the pinned commit or cuts its history.",
    ),
    (
        "A clone from `actions/checkout` with its default fetch depth is shallow.",
        "A clone from `actions/checkout` with its default fetch depth is shallow.",
    ),
    (
        "A row states what the repository says about a day. It does not prove the "
        "work.",
        "A row states what the repository says about a day. It does not prove the "
        "work.",
    ),
    (
        "The ledger holds no personal reflection.",
        "This guide holds no personal reflection.",
    ),
    (
        'The ledger guide says: "The personal retrospective, the CV and LinkedIn '
        'update and the job applications are for Ajay."',
        "The personal retrospective, the CV and LinkedIn update and the job "
        "applications are for Ajay.",
    ),
)


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    # Only the Commands section runs the ledger. Later blocks run gh.
    text = (ROOT / GUIDE).read_text(encoding="utf-8")
    documented = commands(text.split("\n## Commands\n", 1)[1].split("\n## ")[0], MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{retro_cli.__name__}:main"
    assert [words[0] for words in found] == ["ledger", "verify"]
    assert found == documented
    for words in found:
        parsed = retro_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_and_rule_states_its_guide_value():
    text = flat(section())
    found = guide()

    for statement, *sources in (*FIGURES, *RULES):
        assert statement in text, statement
        for source in sources:
            assert source in found, source


def test_the_section_names_the_exit_codes_the_ci_job_and_the_work_of_ajay():
    text = flat(section())

    assert (retro_cli.EXIT_OK, retro_cli.EXIT_REJECTED) == (0, 1)
    assert (retro_cli.EXIT_INVALID, retro_cli.EXIT_UNAVAILABLE) == (2, 3)
    assert retro_cli.EXIT_INTERRUPTED == 130
    for words in (
        "The retro commands exit 0 on success, and `verify` exits 1 for a report "
        "that fails verification.",
        "CI job `retro-contracts` fetches the full history and runs the ledger "
        "tests on Linux without torch.",
        "On a clone of depth 1, the installed `ledger` must exit 3 and write no "
        "report.",
        "Ajay must still write the personal retrospective, update the CV and "
        "LinkedIn profile and send the job applications.",
    ):
        assert words in text, words
    assert "On a clone of depth 1, the installed `ledger` must exit 3" in guide()
    # The section states no reflection of its own.
    for word in ("watched", "learned", "felt", "enjoyed", "proud"):
        assert word not in text, word
