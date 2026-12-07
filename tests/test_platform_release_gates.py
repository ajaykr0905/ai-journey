"""Tests of the Day 90 definition of done: its strict loader and its evidence check."""

import copy
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from ai_journey import platform_release_gates
from ai_journey.platform_release_gates import (
    CONDITION_TEXTS,
    RELEASE_RULE,
    Condition,
    DefinitionOfDone,
    Evidence,
    Quote,
    check_gates,
    ci_jobs,
    gate_lines,
    load_definition,
    parse_definition,
    tracked_files,
)
from ai_journey.platform_release_io import (
    PlatformReleaseError,
    PlatformReleaseUnavailableError,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-definition-of-done.json"
# The statuses of the scored baseline of the repository at origin/main 09ad4e7d.
BASELINE = (
    "met",
    "met",
    "met",
    "not-met",
    "not-met",
    "partly-met",
    "partly-met",
    "partly-met",
    "partly-met",
    "not-met",
)
# Day 90 adds the clean-environment audit, the release report with its diagram
# and the demo. So condition 10 moves from not-met to partly-met. No other
# status moves.
STATUSES = (*BASELINE[:9], "partly-met")
# The Quick start line that installs the package, as the CI job test does.
INSTALL = re.compile(r"^python -m pip install (?:-e )?\.$", flags=re.M)
QUICK_START_GAP = (
    "The README Quick start does not install the package, so a new venv that "
    "follows it cannot run its console scripts."
)
# The commit of the pinned run of each guide. Neither commit is on main.
RUN_COMMITS = {
    "docs/gloo-allreduce-lab.md": "d6abe0fe",
    "docs/serve-load-test-lab.md": "f456515e",
}
WORKFLOW = """name: CI
on:
  push:
  pull_request:
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - run: echo test
  lab-contracts:
    runs-on: ubuntu-latest
"""


def raw():
    return json.loads(PATH.read_text(encoding="utf-8"))


def in_git_checkout():
    return (ROOT / ".git").exists() and shutil.which("git") is not None


def git(root, *argv):
    subprocess.run(
        ["git", "-C", str(root), *argv],
        check=True,
        capture_output=True,
        env={
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GIT_")
        },
    )


def repository(tmp_path, files, untracked=()):
    """A git work tree with ``files`` added to the index and ``untracked`` beside."""

    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    for name, body in {**files, **dict.fromkeys(untracked, "local\n")}.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    git(root, "add", "--", *files)
    return root


def definition(evidence_of):
    """The pinned definition with the evidence of condition 1 replaced."""

    pinned = load_definition(PATH)
    first = pinned.condition(1)
    changed = Condition(
        id=1,
        title=first.title,
        text=first.text,
        status=first.status,
        evidence=evidence_of,
        gap=first.gap,
    )
    return DefinitionOfDone(
        name=pinned.name,
        statement=pinned.statement,
        release_rule=pinned.release_rule,
        conditions=(changed, *pinned.conditions[1:]),
    )


def test_the_pinned_definition_loads_and_reads_back_from_its_mapping():
    config = load_definition(PATH)

    assert config.name == "day-90-definition-of-done"
    assert config.to_mapping() == raw()
    assert parse_definition(config.to_mapping()) == config
    assert config.release_rule == RELEASE_RULE
    with pytest.raises(PlatformReleaseError, match="no condition 11"):
        config.condition(11)


def test_each_condition_holds_the_exact_words_and_its_status():
    config = load_definition(PATH)
    release = config.condition(10).evidence

    assert len(CONDITION_TEXTS) == 10
    assert [item.id for item in config.conditions] == list(range(1, 11))
    assert [item.text for item in config.conditions] == list(CONDITION_TEXTS)
    assert tuple(item.status for item in config.conditions) == STATUSES
    moved = [index + 1 for index in range(10) if STATUSES[index] != BASELINE[index]]
    assert moved == [10]
    assert {
        "docs/inference-platform-release.md",
        "tests/test_platform_release_recorded.py",
    } <= set(release.paths)
    assert "The repository has no public release tag." in config.condition(10).gap
    # Nothing on this host runs NVIDIA GPUs, vLLM or SGLang.
    assert config.condition(4).status == "not-met"
    assert config.condition(5).status == "not-met"
    for item in config.conditions:
        assert item.gap is not None, item.id
        assert ";" not in item.gap and item.gap.isascii(), item.id


def change(path, value):
    def edit(config):
        target = config
        for key in path[:-1]:
            target = target[key]
        if value is DELETE:
            del target[path[-1]]
        else:
            target[path[-1]] = value

    return edit


DELETE = object()
FIRST = ("conditions", 0)
TENTH = ("conditions", 9)


def swap_two(config):
    items = config["conditions"]
    items[0], items[1] = items[1], items[0]


def drop_last(config):
    config["conditions"].pop()


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        (change(("extra",), 1), "fields mismatch"),
        (change(("release_rule",), DELETE), "fields mismatch"),
        (change(("schema_version",), True), "schema_version"),
        (change(("schema_version",), 2), "schema_version"),
        (change(("release_rule",), RELEASE_RULE[:-1]), "release_rule"),
        (change((*FIRST, "text"), CONDITION_TEXTS[0].lower()), "exact words"),
        (change((*FIRST, "id"), 2), "condition 2 text must be the exact words"),
        (change((*FIRST, "id"), 11), "integer in"),
        (change((*FIRST, "id"), True), "integer in"),
        (change((*FIRST, "status"), "done"), "status"),
        (change((*TENTH, "gap"), None), "must state its gap"),
        (change((*FIRST, "gap"), "x" * 901), "printable ASCII"),
        (change((*FIRST, "title"), "it's done"), "title"),
        (change((*FIRST, "evidence", "paths"), ["/etc/hosts"]), "relative POSIX"),
        (change((*FIRST, "evidence", "paths"), ["docs/../x.md"]), "relative POSIX"),
        (change((*FIRST, "evidence", "paths"), ["a.md", "a.md"]), "repeat"),
        (change((*FIRST, "evidence", "ci_jobs"), ["Test"]), "slug"),
        (change((*FIRST, "evidence", "quotes"), [{"file": "README.md"}]), "mismatch"),
        (
            change(
                (*FIRST, "evidence", "quotes"), [{"file": "README.md", "text": " x"}]
            ),
            "printable ASCII",
        ),
        (
            change((*FIRST, "evidence"), {"paths": [], "ci_jobs": [], "quotes": []}),
            "at least one item",
        ),
        (change((*FIRST, "evidence", "paths"), "README.md"), "JSON array"),
        (swap_two, "id order"),
        (drop_last, "id order"),
    ),
)
def test_a_bad_definition_is_refused(edit, message):
    config = raw()
    edit(config)

    with pytest.raises(PlatformReleaseError, match=message):
        parse_definition(config)


def test_a_definition_file_is_read_strictly(tmp_path):
    duplicated = tmp_path / "duplicate.json"
    duplicated.write_text('{"name": 1, "name": 2}', encoding="utf-8")
    with pytest.raises(PlatformReleaseError, match="duplicate JSON key"):
        load_definition(duplicated)
    link = tmp_path / "link.json"
    link.symlink_to(PATH)
    with pytest.raises(PlatformReleaseError, match="non-symlink"):
        load_definition(link)
    unhashable = raw()
    unhashable["conditions"][0]["evidence"]["paths"] = [{"a": 1}]
    with pytest.raises(PlatformReleaseError):
        parse_definition(copy.deepcopy(unhashable))


def test_ci_jobs_reads_the_top_level_jobs_only():
    assert ci_jobs(WORKFLOW) == ("test", "lab-contracts")
    with pytest.raises(PlatformReleaseError, match="no top-level jobs"):
        ci_jobs("on:\n  push:\n")


@pytest.mark.skipif(not in_git_checkout(), reason="the checkout has no git metadata")
def test_the_pinned_evidence_holds_in_this_checkout():
    results = check_gates(load_definition(PATH), ROOT, tracked_files(ROOT))
    lines = gate_lines(results)

    assert all(result.holds for result in results), lines
    assert len(lines) == 11
    assert lines[0].startswith("gate id=1 status=met paths=3/3 ci_jobs=1/1 quotes=1/1 ")
    assert lines[9].startswith(
        "gate id=10 status=partly-met paths=8/8 ci_jobs=2/2 quotes=2/2 "
    )
    assert lines[-1] == (
        "gates conditions=10 met=3 partly_met=5 not_met=2 evidence=60/60 missing=0 "
        "holds=true"
    )


def test_each_kind_of_missing_evidence_is_named(tmp_path):
    root = repository(
        tmp_path,
        {
            ".github/workflows/ci.yml": WORKFLOW,
            "docs/guide.md": "The audit ran\nin a fresh\n  environment.\n",
            "src/lab.py": "VALUE = 1\n",
        },
        untracked=("notes/local.md",),
    )
    (root / "docs/link.md").symlink_to(root / "docs/guide.md")
    git(root, "add", "docs/link.md")
    evidence = Evidence(
        paths=("src/lab.py", "notes/local.md", "docs/link.md", "src/gone.py"),
        ci_jobs=("test", "lab-contracts", "gpu-contracts"),
        quotes=(
            Quote("docs/guide.md", "The audit ran in a fresh environment."),
            Quote("docs/guide.md", "The audit ran on a GPU."),
            Quote("notes/local.md", "local"),
        ),
    )

    results = check_gates(definition(evidence), root, tracked_files(root))
    first = results[0]

    assert not first.holds
    assert first.counts == {"path": (1, 4), "ci_job": (2, 3), "quote": (1, 3)}
    assert [(item.kind, item.item, item.reason) for item in first.missing] == [
        ("path", "notes/local.md", "git does not track it"),
        ("path", "docs/link.md", "it is not a regular file"),
        ("path", "src/gone.py", "git does not track it"),
        ("ci_job", "gpu-contracts", ".github/workflows/ci.yml has no such job"),
        (
            "quote",
            "docs/guide.md: The audit ran on a GPU.",
            "the file does not hold these words",
        ),
        ("quote", "notes/local.md: local", "git does not track it"),
    ]
    lines = gate_lines(results)
    assert lines[0] == (
        "gate id=1 status=met paths=1/4 ci_jobs=2/3 quotes=1/3 holds=false "
        "title='Small PyTorch transformer, open data'"
    )
    assert lines[1] == (
        "missing id=1 kind=path item='notes/local.md' reason='git does not track it'"
    )
    assert lines[-1].endswith(" holds=false")


def test_a_checkout_without_the_workflow_fails_every_ci_job(tmp_path):
    root = repository(tmp_path, {"README.md": "words\n"})
    evidence = Evidence(paths=("README.md",), ci_jobs=("test",), quotes=())

    (first, *_) = check_gates(definition(evidence), root, tracked_files(root))

    assert [(item.item, item.reason) for item in first.missing] == [
        ("test", ".github/workflows/ci.yml cannot be read")
    ]


def test_git_must_list_the_files_of_the_top_of_a_work_tree(tmp_path, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(PlatformReleaseUnavailableError, match="not a git work tree"):
        tracked_files(plain)
    root = repository(tmp_path, {"docs/guide.md": "words\n"})
    with pytest.raises(PlatformReleaseUnavailableError, match="top directory"):
        tracked_files(root / "docs")
    with pytest.raises(TypeError):
        tracked_files(str(root))
    monkeypatch.setattr(platform_release_gates.shutil, "which", lambda name: None)
    with pytest.raises(PlatformReleaseUnavailableError, match="git is not on PATH"):
        tracked_files(root)


def test_a_git_variable_of_the_caller_does_not_pick_another_repository(
    tmp_path, monkeypatch
):
    root = repository(tmp_path, {"docs/guide.md": "words\n"})
    other = tmp_path / "other"
    other.mkdir()
    git(other, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))

    assert tracked_files(root) == frozenset({"docs/guide.md"})


def quick_start():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    start = text.index("\n## Quick start\n")
    return text[start : text.index("\n## ", start + 1)]


def test_the_release_gap_names_the_quick_start_only_while_it_skips_the_install():
    gap = load_definition(PATH).condition(10).gap

    assert re.search(r"^ai-journey-[a-z0-9-]+ ", quick_start(), flags=re.M)
    assert (QUICK_START_GAP in gap) is (INSTALL.search(quick_start()) is None)
    assert INSTALL.search("x\npython -m pip install -e .\ny")
    assert INSTALL.search("python -m pip install .")
    assert not INSTALL.search("python -m pip install -r requirements.txt")


def test_the_release_gap_names_the_run_commit_of_two_guides():
    gap = load_definition(PATH).condition(10).gap

    for path, commit in RUN_COMMITS.items():
        text = " ".join((ROOT / path).read_text(encoding="utf-8").split())
        assert f"commit `{commit}`" in text, path
        assert commit in gap


def history(*argv):
    return subprocess.run(
        ["git", "-C", str(ROOT), *argv],
        capture_output=True,
        text=True,
        check=False,
        env={
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GIT_")
        },
    )


@pytest.mark.skipif(not in_git_checkout(), reason="the checkout has no git metadata")
def test_the_run_commits_of_the_two_guides_are_not_in_this_history():
    if history("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("a shallow clone does not hold the whole history")
    for commit in RUN_COMMITS.values():
        result = history("merge-base", "--is-ancestor", commit, "HEAD")
        # 0: an ancestor of HEAD. 1: not an ancestor. 128: git has no such commit.
        assert result.returncode in (1, 128), (commit, result.stderr)


def test_the_gap_of_condition_6_names_what_the_measured_reports_leave_out():
    gap = load_definition(PATH).condition(6).gap
    paths = sorted((ROOT / "config").glob("day-90-recorded-*-report.json"))

    assert (
        "The measured Day 86 to 89 reports name the machine type and the software "
        "versions, but not the chip or the memory size." in gap
    )
    assert len(paths) == 4
    for path in paths:
        environment = json.loads(path.read_text(encoding="utf-8"))["environment"]
        assert "platform_machine" in environment, path.name
        assert "python_version" in environment and "torch_version" in environment
        for key in environment:
            for word in ("chip", "cpu_model", "memory", "ram"):
                assert word not in key, (path.name, key)


# File names that the Day 70 code writes into a run directory, as
# serving_recovery_experiment, serving_recovery_report and recovery_cli name them.
DAY_70_RUN_FILES = {"attempts.json", "trace.json", "report.json"}


@pytest.mark.skipif(not in_git_checkout(), reason="the checkout has no git metadata")
def test_the_gap_of_condition_7_names_the_run_reports_that_are_not_tracked():
    gap = load_definition(PATH).condition(7).gap

    assert "The Day 70 run reports are not in the repository." in gap
    names = {Path(path).name for path in tracked_files(ROOT)}
    assert not names & DAY_70_RUN_FILES
