"""Tests of the head counts of the Day 90 ledger: files, CI jobs, scripts, readiness."""

import copy
import json
from pathlib import Path

import pytest
from test_retro_git import RepoBuilder

from ai_journey.retro_config import FileCount, RetroError, load_config, parse_config
from ai_journey.retro_counts import (
    ci_jobs,
    console_scripts,
    file_count,
    head_mapping,
    readiness_entries,
)
from ai_journey.retro_git import TreeEntry, open_repository

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-retrospective.json"
CONFIG = load_config(PATH)
WORKFLOW = """name: CI

on:
  push:
  pull_request:

jobs:
  # The unit tests.
  test:
    runs-on: ubuntu-latest
    steps:
      - name: Run
        run: |
          echo "  fake:"
          python -m pytest

  lint-only:
    runs-on: ubuntu-latest
# A comment in column 0 does not end the jobs block.
  docs:
    runs-on: ubuntu-latest

concurrency:
  group: ci
  other:
"""
PYPROJECT = """[project]
name = "small"
version = "0.1.0"

[project.scripts]
small-b = "small.b:main"
small-a = "small.a:main"
"""
READINESS = {"required_files": ["a", "b", "c"], "optional_env": []}


def pinned_to(commit):
    raw = copy.deepcopy(CONFIG.to_mapping())
    raw["commit"] = commit
    return parse_config(raw)


def entry(path):
    return TreeEntry("100644", "0" * 40, path)


def test_a_file_count_takes_only_the_blobs_directly_in_its_directory():
    entries = [
        entry(path)
        for path in (
            "tests/test_a.py",
            "tests/test_b.py",
            "tests/helper.py",
            "tests/sub/test_c.py",
            "tests/test_d.txt",
            "testsx/test_e.py",
            "test_f.py",
        )
    ]

    assert file_count(entries, FileCount("tests", "tests", "test_", ".py")) == 2
    assert file_count(entries, FileCount("all_py", "tests", "", ".py")) == 3
    with pytest.raises(RetroError, match="FileCount"):
        file_count(entries, ("tests", "tests", "test_", ".py"))


def test_the_ci_jobs_come_from_the_lines_of_the_jobs_block():
    assert ci_jobs(WORKFLOW) == ["test", "lint-only", "docs"]


@pytest.mark.parametrize(
    ("text", "message"),
    (
        ("name: CI\n", "once"),
        ("jobs:\n  a:\n    x: 1\njobs:\n  b:\n", "once"),
        ("jobs:\n  test: {runs-on: ubuntu-latest}\n", "not a job key"),
        ("jobs:\n  'test':\n", "not a job key"),
        ("jobs:\n  a:\n  a:\n", "repeats a job"),
        ("jobs:\n\nnext:\n  a:\n", "no jobs"),
        ("jobs: # the jobs\n  a:\n", "once"),
    ),
)
def test_a_workflow_that_the_text_parse_cannot_read_is_refused(text, message):
    with pytest.raises(RetroError, match=message):
        ci_jobs(text)


def test_the_console_scripts_come_from_the_project_scripts_table():
    assert console_scripts(PYPROJECT) == ["small-a", "small-b"]
    with pytest.raises(RetroError, match="not valid TOML"):
        console_scripts("[project\n")
    with pytest.raises(RetroError, match=r"\[project\] table"):
        console_scripts('[tool.x]\nname = "y"\n')
    with pytest.raises(RetroError, match="to a string"):
        console_scripts('[project]\nname = "x"\n')
    with pytest.raises(RetroError, match="to a string"):
        console_scripts("[project.scripts]\na = 1\n")


def test_the_readiness_entries_are_the_lengths_of_its_lists():
    payload = json.dumps(READINESS).encode()

    assert readiness_entries(payload, "r.json") == {
        "optional_env": 0,
        "required_files": 3,
    }
    for bad, message in (
        (b'{"a": [], "a": []}', "not strict JSON"),
        (b"\xff", "not strict UTF-8 JSON"),
        (b"[]", "non-empty object"),
        (b"{}", "non-empty object"),
        (b'{"a": 1}', "a must be a list"),
    ):
        with pytest.raises(RetroError, match=message):
            readiness_entries(bad, "r.json")


def test_the_head_counts_read_only_the_tree_of_the_pinned_commit(tmp_path):
    builder = RepoBuilder(tmp_path / "repo")
    files = {
        "PROGRESS.md": "# Progress\n",
        "README.md": "# Small\n",
        ".github/workflows/ci.yml": WORKFLOW,
        "pyproject.toml": PYPROJECT,
        "config/deployment_readiness.json": json.dumps(READINESS),
        "config/day-90-retrospective.json": "{}\n",
        "config/sub/nested.json": "{}\n",
        "docs/guide.md": "# Guide\n",
        "docs/notes/inner.md": "# Inner\n",
        "src/ai_journey/__init__.py": "",
        "src/ai_journey/retro_cli.py": "",
        "src/ai_journey/data/table.py": "",
        "tests/test_retro_cli.py": "",
        "tests/conftest.py": "",
    }
    first = builder.commit("Add a small tree", files)
    builder.commit(
        "Add a later job",
        {
            ".github/workflows/ci.yml": WORKFLOW.replace("  docs:", "  late:\n  docs:"),
            "tests/test_late.py": "",
        },
    )
    builder.write({"docs/uncommitted.md": "# Not in a commit\n"})
    counts = head_mapping(pinned_to(first), open_repository(builder.path, first))

    assert counts == {
        "tracked_files": 14,
        "files": {
            "configs": 2,
            "guides": 1,
            "source_modules": 2,
            "test_files": 1,
        },
        "ci_jobs": 3,
        "console_scripts": 2,
        "readiness_entries": {"optional_env": 0, "required_files": 3},
    }
    with pytest.raises(RetroError, match="pin the commit of the config"):
        head_mapping(pinned_to(builder.head()), open_repository(builder.path, first))


@pytest.fixture(scope="module")
def pinned():
    repository = open_repository(PATH.parent, CONFIG.commit)
    scripts = console_scripts(repository.text(CONFIG.inputs.pyproject.path))
    return scripts, head_mapping(CONFIG, repository)


def test_the_pinned_head_counts(pinned):
    scripts, counts = pinned

    assert counts == {
        "tracked_files": 2485,
        "files": {
            "configs": 73,
            "guides": 84,
            "source_modules": 956,
            "test_files": 1290,
        },
        "ci_jobs": 46,
        "console_scripts": 96,
        "readiness_entries": {
            "optional_env": 0,
            "required_commands": 1,
            "required_directories": 3,
            "required_env": 0,
            "required_files": 2170,
        },
    }
    # The parent branch adds the console script of this lab after the pin.
    assert "ai-journey-retro" not in scripts
    assert len(scripts) == counts["console_scripts"]
