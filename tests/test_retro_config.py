"""Tests of the strict Day 90 retrospective config loader."""

import copy
import json
import re
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pytest

from ai_journey.retro_config import (
    RetroError,
    load_config,
    parse_config,
    read_config,
    repo_path,
    table_cells,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-retrospective.json"


def raw():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_reads_back_from_its_mapping():
    config = load_config(PATH)

    assert config.name == "day-90-retrospective"
    assert parse_config(config.to_mapping()) == config
    assert config.to_mapping() == raw()
    assert read_config(PATH)[0] == PATH.read_bytes()
    assert config.curriculum.start == "2026-09-05"
    assert config.curriculum.days == 90
    assert config.inputs.progress.path == "PROGRESS.md"
    assert config.inputs.daily_map.path == "README.md"
    assert config.inputs.daily_map.heading == "## Daily map"
    assert config.inputs.gaps.phrase == "Ajay must still"
    assert config.counting.utc_offset == "+05:30"
    assert config.counting.offset_seconds == 5 * 3600 + 30 * 60
    assert config.counting.zone.utcoffset(None) == timedelta(hours=5, minutes=30)
    assert (
        config.counting.first_pull_request_day,
        config.counting.last_pull_request_day,
    ) == (71, 89)
    assert [item.key for item in config.counting.file_counts] == [
        "configs",
        "guides",
        "source_modules",
        "test_files",
    ]


def test_the_commit_is_the_full_sha_of_the_reviewed_head_of_main():
    config = load_config(PATH)

    # 09ad4e7d is the merge of pull request #122, the head of main when the
    # lab started. Its full SHA-1 keeps later commits out of every count.
    assert config.commit == "09ad4e7de876e46b344bdaca42de73d5e693c2ef"
    assert config.commit.startswith("09ad4e7d")


def test_day_n_is_the_start_date_plus_n_minus_one_days():
    curriculum = load_config(PATH).curriculum

    assert curriculum.date_of(0) == date(2026, 9, 4)
    assert curriculum.date_of(1) == date(2026, 9, 5)
    assert curriculum.date_of(90) == date(2026, 12, 3)
    for day in range(0, 94):
        when = date(2026, 9, 4) + timedelta(days=day)
        assert curriculum.date_of(day) == when
        assert curriculum.day_of(when) == day


def test_the_phases_cover_day_0_to_day_90_in_order():
    config = load_config(PATH)

    days = [
        day
        for phase in config.phases
        for day in range(phase.first_day, phase.last_day + 1)
    ]
    assert days == list(range(0, 91))
    assert [phase.first_day for phase in config.phases] == [0, 15, 39, 51, 71]
    assert config.phases[-1].last_day == config.curriculum.days


def test_the_input_paths_are_files_of_the_tree_and_their_headers_are_tables():
    config = load_config(PATH)

    assert config.inputs.paths() == (
        ".github/workflows/ci.yml",
        "PROGRESS.md",
        "README.md",
        "config/deployment_readiness.json",
        "pyproject.toml",
    )
    assert table_cells(config.inputs.progress.header) == (
        "Day",
        "Code status",
        "Lecture status",
        "Manual evidence",
    )
    assert config.inputs.progress.width == 4
    assert table_cells(config.inputs.daily_map.header) == ("Day", "Date", "Focus")


def change(path, value):
    def edit(config):
        target = config
        for key in path[:-1]:
            target = target[key]
        if value is KeyError:
            del target[path[-1]]
        else:
            target[path[-1]] = value

    return edit


def phases(edit):
    def apply(config):
        edit(config["phases"])

    return apply


BAD = (
    (change(("schema_version",), 2), "schema_version"),
    (change(("schema_version",), True), "schema_version"),
    (change(("extra",), 1), "extra"),
    (change(("statement",), KeyError), "missing"),
    (change(("name",), "Day 90"), "slug"),
    (change(("commit",), "09ad4e7d"), "40 lowercase hex"),
    (
        change(("commit",), "09AD4E7DE876E46B344BDACA42DE73D5E693C2EF"),
        "40 lowercase hex",
    ),
    (change(("curriculum", "start"), "2026-02-30"), "calendar date"),
    (change(("curriculum", "start"), "5 Sep 2026"), "YYYY-MM-DD"),
    (change(("curriculum", "days"), 0), "curriculum days"),
    (change(("curriculum", "days"), 90.0), "curriculum days"),
    (change(("inputs", "progress", "path"), "/etc/passwd"), "repo-relative"),
    (change(("inputs", "progress", "path"), "../PROGRESS.md"), "repo-relative"),
    (change(("inputs", "progress", "path"), "docs/./a.md"), "repo-relative"),
    (change(("inputs", "progress", "path"), "docs//a.md"), "repo-relative"),
    (change(("inputs", "workflow", "path"), "ci yml"), "repo-relative"),
    (change(("inputs", "progress", "header"), "| Code status | Day |"), "start with"),
    (change(("inputs", "progress", "header"), "Day | Code status"), "start and end"),
    (change(("inputs", "daily_map", "header"), "| Day | Focus |"), "columns"),
    (change(("inputs", "daily_map", "heading"), "Daily map"), "level-2"),
    (change(("inputs", "daily_map", "heading"), "### Daily map"), "level-2"),
    (change(("inputs", "gaps", "phrase"), " Ajay"), "printable ASCII"),
    (change(("inputs", "gaps", "extra"), "x"), "extra"),
    (change(("counting", "date"), "committer"), "author"),
    (change(("counting", "utc_offset"), "+0530"), "HH:MM"),
    (change(("counting", "utc_offset"), "+14:30"), "14:00"),
    (change(("counting", "utc_offset"), "+05:75"), "14:00"),
    (change(("counting", "pull_request_days", "first"), 90), "exceed"),
    (change(("counting", "pull_request_days", "first"), 0), r"\[1, 90\]"),
    (change(("counting", "pull_request_days", "last"), 91), r"\[1, 90\]"),
    (change(("counting", "file_counts"), {}), "nonempty"),
    (
        change(
            ("counting", "file_counts", "Guides"),
            {"directory": "docs", "prefix": "", "suffix": ".md"},
        ),
        "lowercase",
    ),
    (change(("counting", "file_counts", "guides", "suffix"), ""), "suffix"),
    (change(("counting", "file_counts", "guides", "prefix"), "a b"), "prefix"),
    (
        change(("counting", "file_counts", "guides", "directory"), "/docs"),
        "repo-relative",
    ),
    (phases(lambda items: items.pop(1)), "must start at Day 15"),
    (phases(lambda items: items[1].update(first_day=14)), "must start at Day 15"),
    (phases(lambda items: items[-1].update(last_day=89)), "end at the last day"),
    (phases(lambda items: items[0].update(key="gpu-and-serving")), "repeat"),
    (phases(lambda items: items[0].update(first_day=True)), "integer day"),
    (phases(lambda items: items[2].update(last_day=38)), "exceed"),
    (phases(lambda items: items[0].update(title="")), "title"),
    (change(("phases",), {}), "JSON array"),
)


@pytest.mark.parametrize(("edit", "message"), BAD)
def test_the_loader_refuses_each_broken_field(edit, message):
    config = copy.deepcopy(raw())
    edit(config)

    with pytest.raises(RetroError, match=message):
        parse_config(config)


def test_read_config_refuses_unbounded_duplicate_and_non_finite_json(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(RetroError, match="duplicate"):
        load_config(path)
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(RetroError, match="non-finite"):
        load_config(path)
    path.write_bytes(b" " * (64 * 1024 + 1))
    with pytest.raises(RetroError, match="exceeds"):
        load_config(path)
    with pytest.raises(RetroError, match="regular non-symlink"):
        load_config(tmp_path / "missing.json")
    link = tmp_path / "link.json"
    link.symlink_to(PATH)
    with pytest.raises(RetroError, match="regular non-symlink"):
        load_config(link)


@pytest.mark.parametrize(
    "value",
    ("README.md", ".github/workflows/ci.yml", "src/ai_journey/retro_config.py"),
)
def test_repo_paths_accept_plain_relative_paths(value):
    assert repo_path(value, "path") == value


def test_the_pinned_inputs_are_files_of_the_pinned_tree_by_git_ls_tree():
    config = load_config(PATH)
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-tree", "--name-only", config.commit, "--"]
        + list(config.inputs.paths()),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    # The paths name files of the pinned commit, not of the working tree.
    assert listed.returncode == 0, listed.stderr
    assert sorted(listed.stdout.split()) == sorted(config.inputs.paths())
    assert re.fullmatch(r"[0-9a-f]{40}", config.commit)
