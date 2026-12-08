"""Tests of the sealed Day 90 ledger, on a small repository and on this one.

``small_ledger`` makes a repository with every input of the ledger and one
pull request for Day 71. It writes a config that pins its head beside the
inputs, out of the commit. The verifier and CLI tests import it.
"""

import copy
import json
from pathlib import Path

import pytest
from test_retro_git import RepoBuilder

from ai_journey.kernel_launch_io import canonical_json_bytes
from ai_journey.retro_config import RetroError, load_config, parse_config
from ai_journey.retro_git import locate_git_dir, open_repository, run_git
from ai_journey.retro_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    REPORT_FIELDS,
    REPORT_KIND,
    RULES,
    build_from_file,
    build_report,
    report_digest,
    seal_report,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-retrospective.json"
CONFIG = load_config(PATH)
SMALL_FILES = {
    "PROGRESS.md": (
        "# Progress\n\n"
        "| Day | Code status | Lecture status | Manual evidence |\n"
        "|---:|---|---|---|\n"
        "| 0 | Set up the repository | Not started | None |\n"
        "| 70 | Release notes | Not started | None |\n"
        "| 71 | A Day 71 lab | Not started | None |\n"
    ),
    "README.md": (
        "# Small journey\n\n"
        "## Day 71 lab\n\n"
        "The lab runs on the CPU. Ajay must still watch the Day 71 lecture.\n\n"
        "## Daily map\n\n"
        "| Day | Date | Focus |\n"
        "|---:|:---:|---|\n"
        "| 0 | 2026-09-04 | Setup |\n"
        "| 70 | 2026-11-13 | Release |\n\n"
        "## License\n\nMIT\n"
    ),
    ".github/workflows/ci.yml": (
        "name: CI\non:\n  push:\njobs:\n  test:\n    runs-on: ubuntu-latest\n"
        "  lint:\n    runs-on: ubuntu-latest\n"
    ),
    "pyproject.toml": (
        '[project]\nname = "small"\nversion = "0.1.0"\n\n'
        '[project.scripts]\nsmall = "small:main"\n'
    ),
    "config/deployment_readiness.json": '{"required_files": ["README.md"]}\n',
}


def pinned_to(commit):
    raw = copy.deepcopy(CONFIG.to_mapping())
    raw["commit"] = commit
    return parse_config(raw)


def small_ledger(path, files=None):
    """Make the small repository; return its builder and its config path."""

    builder = RepoBuilder(path)
    builder.commit(
        "Initial commit", files or SMALL_FILES, when="2026-11-13T09:00:00+05:30"
    )
    builder.branch("lab")
    builder.commit(
        "Add the Day 71 lab",
        {"src/ai_journey/lab71.py": "X = 71\n"},
        when="2026-11-14T08:00:00+05:30",
    )
    builder.checkout("main")
    head = builder.merge(
        "lab",
        "Merge pull request #85 from owner/engineering/2026-11-14-day-71-lab",
        when="2026-11-15T21:00:00+05:30",
    )
    config = builder.path / "config/day-90-retrospective.json"
    config.write_text(json.dumps(pinned_to(head).to_mapping(), indent=2) + "\n")
    return builder, config


def test_the_small_report_holds_every_part_of_the_ledger(tmp_path):
    builder, path = small_ledger(tmp_path / "repo")
    config, report = build_from_file(path)
    head = builder.head()

    assert tuple(report) == REPORT_FIELDS
    assert report["kind"] == REPORT_KIND and report["schema_version"] == 1
    assert report["config"] == config.to_mapping()
    assert report["rules"] == RULES
    assert report["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert report["commit"] == {
        "sha": head,
        "tree": builder.git("rev-parse", "HEAD^{tree}"),
        "parents": builder.git("rev-parse", "HEAD^1", "HEAD^2").split(),
        "date": "2026-11-15",
        "day": 72,
        "input_blobs": {
            name: builder.git("rev-parse", f"HEAD:{name}")
            for name in sorted(SMALL_FILES)
        },
    }
    assert report["head"] == {
        "tracked_files": 6,
        "files": {"configs": 1, "guides": 0, "source_modules": 1, "test_files": 0},
        "ci_jobs": 2,
        "console_scripts": 1,
        "readiness_entries": {"required_files": 1},
    }
    assert report["gaps"]["sections"] == [
        {
            "section": "Day 71 lab",
            "sentences": ["Ajay must still watch the Day 71 lecture."],
        }
    ]
    assert report["rows"]["both"] == [0, 70]
    assert report["rows"]["progress_only"] == [71]
    assert report["pull_requests"]["days"][0] == {
        "day": 71,
        "date": "2026-11-14",
        "branch_prs": [85],
        "inferred_prs": [],
        "reached_main_on": "2026-11-15",
        "days_behind": 1,
    }
    assert report["summary"] == {
        "commits": 3,
        "non_merge_commits": 2,
        "merge_commits": 1,
        "pull_request_merges": 1,
        "first_commit_date": "2026-11-13",
        "first_commit_day": 70,
        "dates_with_commits": 3,
        "curriculum_days_without_commits": 87,
        "commits_in_curriculum": 3,
        "commits_after_curriculum": 0,
        "days": 91,
        "days_with_both_rows": 2,
        "days_with_progress_row_only": 1,
        "days_with_daily_map_row_only": 0,
        "days_with_neither_row": 88,
        "pull_request_days": 19,
        "pull_request_days_with_branch_pr": 1,
        "pull_request_days_reached_main_late": 1,
        "most_days_behind": 1,
        "most_days_behind_days": [71],
        "open_gap_sentences": 1,
        "open_gap_sections": 1,
    }


def test_a_build_ignores_the_working_tree_and_gives_the_same_bytes(tmp_path):
    builder, path = small_ledger(tmp_path / "repo")
    _, first = build_from_file(path)
    builder.write(
        {
            "README.md": "# Changed\n",
            "PROGRESS.md": "# Changed\n",
            "docs/new.md": "# New\n",
        }
    )
    _, second = build_from_file(path)

    assert canonical_json_bytes(first) == canonical_json_bytes(second)


def test_a_missing_input_or_a_wrong_pin_is_refused(tmp_path):
    files = {
        key: value for key, value in SMALL_FILES.items() if key != "pyproject.toml"
    }
    builder, path = small_ledger(tmp_path / "repo", files)

    with pytest.raises(RetroError, match=r"lacks the input files \['pyproject.toml'\]"):
        build_from_file(path)
    config = load_config(path)
    with pytest.raises(TypeError, match="RetroConfig"):
        build_report(config.to_mapping(), open_repository(builder.path, config.commit))
    first = builder.git("rev-parse", "HEAD^1")
    with pytest.raises(RetroError, match="pin the commit of the config"):
        build_report(config, open_repository(builder.path, first))


def test_the_seal_covers_every_other_field(tmp_path):
    _, path = small_ledger(tmp_path / "repo")
    _, report = build_from_file(path)
    sealed = seal_report(report)

    assert sealed[DIGEST_FIELD] == report_digest(report) == report_digest(sealed)
    changed = copy.deepcopy(sealed)
    changed["summary"]["commits"] += 1
    assert report_digest(changed) != sealed[DIGEST_FIELD]
    with pytest.raises(RetroError, match="already sealed"):
        seal_report(sealed)
    with pytest.raises(TypeError, match="mapping"):
        seal_report([])
    with pytest.raises(TypeError, match="mapping"):
        report_digest("report")


@pytest.fixture(scope="module")
def pinned():
    return seal_report(build_from_file(PATH)[1])


def test_the_pinned_summary_and_commit(pinned):
    assert pinned["summary"] == {
        "commits": 2388,
        "non_merge_commits": 2214,
        "merge_commits": 174,
        "pull_request_merges": 87,
        "first_commit_date": "2026-09-15",
        "first_commit_day": 11,
        "dates_with_commits": 74,
        "curriculum_days_without_commits": 19,
        "commits_in_curriculum": 2289,
        "commits_after_curriculum": 99,
        "days": 91,
        "days_with_both_rows": 41,
        "days_with_progress_row_only": 21,
        "days_with_daily_map_row_only": 10,
        "days_with_neither_row": 19,
        "pull_request_days": 19,
        "pull_request_days_with_branch_pr": 17,
        "pull_request_days_reached_main_late": 13,
        "most_days_behind": 8,
        "most_days_behind_days": [84],
        "open_gap_sentences": 18,
        "open_gap_sections": 8,
    }
    commit = pinned["commit"]
    assert commit["sha"] == CONFIG.commit
    assert (commit["date"], commit["day"]) == ("2026-12-06", 93)
    assert commit["tree"] == "e86f81160c7e5ace6f0e8c7cf4aad64378c79ab9"
    git_dir = locate_git_dir(ROOT)
    for name, blob in commit["input_blobs"].items():
        found = run_git(["rev-parse", f"{CONFIG.commit}:{name}"], git_dir=git_dir)
        assert found.decode().strip() == blob
    assert len(commit["parents"]) == 2


def test_the_pinned_report_holds_no_author_identity_or_host_path(pinned):
    text = canonical_json_bytes(pinned).decode("ascii")
    output = run_git(
        ["log", "--format=%an%x00%cn", CONFIG.commit], git_dir=locate_git_dir(ROOT)
    )
    names = {
        name
        for line in output.decode("utf-8", "replace").splitlines()
        for name in line.split("\0")
        if " " in name.strip()
    }

    # The names come from git at test time, and a failure prints only a count.
    assert names
    assert sum(name in text for name in names) == 0
    assert "@" not in text and "noreply" not in text
    assert "/Users/" not in text and "/home/" not in text
    assert len(text) < 200_000
