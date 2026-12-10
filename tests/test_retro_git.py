"""Tests of the git reader of the Day 90 ledger, on small repositories and on this one.

``RepoBuilder`` makes a throwaway repository with fixed author dates. The
other Day 90 tests import it. Its commits live only in a temporary
directory.
"""

import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_journey.retro_config import RetroError, load_config
from ai_journey.retro_git import (
    GitCommandError,
    PinnedRepository,
    RetroUnavailableError,
    git_environment,
    locate_git_dir,
    open_repository,
    run_git,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/day-90-retrospective.json"
IST = timezone(timedelta(hours=5, minutes=30))


class RepoBuilder:
    """A throwaway git repository whose commits carry fixed dates and a test identity."""

    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q", "-b", "main")

    def git(self, *arguments, when=None):
        environment = git_environment()
        environment.update(
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_AUTHOR_NAME="Test Author",
            GIT_AUTHOR_EMAIL="author@example.invalid",
            GIT_COMMITTER_NAME="Test Committer",
            GIT_COMMITTER_EMAIL="committer@example.invalid",
        )
        if when is not None:
            environment.update(GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
        done = subprocess.run(
            ["git", "-c", "commit.gpgsign=false", "-C", str(self.path), *arguments],
            env=environment,
            capture_output=True,
            check=False,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr.decode()
        return done.stdout.decode().strip()

    def write(self, files):
        for name, content in files.items():
            target = self.path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content, encoding="utf-8")

    def commit(self, subject, files=None, *, when="2026-09-15T02:22:40+05:30"):
        self.write(files or {"notes.txt": subject + "\n"})
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", subject, when=when)
        return self.head()

    def branch(self, name, start="main"):
        self.git("checkout", "-q", "-b", name, start)

    def checkout(self, name):
        self.git("checkout", "-q", name)

    def merge(self, branch, subject, *, when="2026-09-16T10:00:00+05:30"):
        self.git("merge", "-q", "--no-ff", "-m", subject, branch, when=when)
        return self.head()

    def head(self):
        return self.git("rev-parse", "HEAD")


def partial_clone(builder, spec, target):
    """Clone the repository of a builder with ``--filter=spec`` and no checkout.

    The serving side allows the filter for this call only, so the source
    repository keeps its config.
    """

    builder.git(
        "clone",
        "-q",
        "--no-checkout",
        f"--filter={spec}",
        "--upload-pack=git -c uploadpack.allowFilter=true upload-pack",
        builder.path.as_uri(),
        str(target),
    )
    return target


@pytest.fixture
def small(tmp_path):
    builder = RepoBuilder(tmp_path / "repo")
    first = builder.commit(
        "Initial commit",
        {"README.md": "# Small\n", "src/pkg/a.py": "A = 1\n"},
        when="2026-09-15T02:22:40+05:30",
    )
    builder.branch("feature")
    side = builder.commit(
        "Add Day 71 notes",
        {"docs/day-71.md": "Day 71\r\n", "src/pkg/b.py": "B = 2\n"},
        when="2026-11-14T06:44:00+05:30",
    )
    builder.checkout("main")
    merge = builder.merge(
        "feature",
        "Merge pull request #7 from owner/engineering/day-71-notes",
        when="2026-11-14T20:35:40+05:30",
    )
    return builder, first, side, merge


def test_the_environment_drops_every_git_variable_of_the_caller():
    environment = git_environment(
        {"GIT_DIR": "/elsewhere", "GIT_WORK_TREE": "/x", "PATH": "/bin", "HOME": "/h"}
    )

    assert not {"GIT_DIR", "GIT_WORK_TREE"} & set(environment)
    assert environment["PATH"] == "/bin" and environment["HOME"] == "/h"
    assert environment["GIT_NO_REPLACE_OBJECTS"] == "1"
    assert environment["GIT_NO_LAZY_FETCH"] == "1"
    assert environment["LC_ALL"] == "C"


def test_records_list_each_commit_with_parents_author_time_and_subject(small):
    builder, first, side, merge = small
    repository = open_repository(builder.path / "src", merge)
    records = {record.sha: record for record in repository.records()}

    assert repository.records()[0].sha == merge
    assert set(records) == {first, side, merge}
    assert records[first].parents == ()
    assert records[side].parents == (first,)
    assert records[merge].parents == (first, side) and records[merge].merge
    stamp = datetime(2026, 11, 14, 20, 35, 40, tzinfo=IST)
    assert records[merge].author_time == int(stamp.timestamp())
    assert records[merge].subject == (
        "Merge pull request #7 from owner/engineering/day-71-notes"
    )
    assert records[side].subject == "Add Day 71 notes"


def test_entries_and_show_read_the_pinned_tree_not_the_working_tree(small):
    builder, first, side, merge = small
    builder.write({"README.md": "# Changed in the working tree\n"})
    (builder.path / "src/pkg/a.py").unlink()
    builder.commit("Add a later file", {"later.txt": "later\n"})
    repository = open_repository(builder.path, merge)

    paths = [entry.path for entry in repository.entries()]
    assert paths == ["README.md", "docs/day-71.md", "src/pkg/a.py", "src/pkg/b.py"]
    assert repository.show("README.md") == b"# Small\n"
    assert repository.show("docs/day-71.md") == b"Day 71\r\n"
    assert repository.text("src/pkg/a.py") == "A = 1\n"
    blob = builder.git("rev-parse", f"{merge}:src/pkg/b.py")
    assert repository.blob_ids()["src/pkg/b.py"] == blob
    assert repository.tree() == builder.git("rev-parse", f"{merge}^{{tree}}")
    # The later commit is not part of the pinned history.
    assert len(repository.records()) == 3
    with pytest.raises(RetroError, match="later.txt is not a file of the pinned"):
        repository.show("later.txt")
    with pytest.raises(RetroError, match="src/pkg is not a file"):
        repository.show("src/pkg")
    with pytest.raises(RetroError, match="repo-relative"):
        repository.show("../README.md")


def test_text_refuses_bytes_that_are_not_utf8(tmp_path):
    builder = RepoBuilder(tmp_path / "repo")
    head = builder.commit("Add bytes", {"data.bin": b"\xff\xfe"})

    with pytest.raises(RetroError, match="not UTF-8"):
        open_repository(builder.path, head).text("data.bin")


def test_a_git_dir_in_the_environment_does_not_move_the_reader(
    small, tmp_path, monkeypatch
):
    builder, _, _, merge = small
    other = RepoBuilder(tmp_path / "other")
    other.commit("Other", {"other.txt": "x\n"})
    monkeypatch.setenv("GIT_DIR", str(other.path / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other.path))

    repository = open_repository(builder.path, merge)
    assert repository.git_dir == Path(builder.git("rev-parse", "--absolute-git-dir"))
    assert len(repository.records()) == 3


def test_a_path_outside_a_repository_is_unavailable(tmp_path):
    outside = tmp_path / "plain"
    outside.mkdir()

    with pytest.raises(RetroUnavailableError, match="not inside a git repository"):
        locate_git_dir(outside)


def test_a_missing_commit_is_unavailable_and_names_the_fix(small):
    builder, *_ = small

    with pytest.raises(RetroUnavailableError, match="not in this clone") as caught:
        open_repository(builder.path, "0" * 40)
    assert "fetch-depth: 0" in str(caught.value)


def test_a_shallow_clone_that_cuts_the_history_is_unavailable(small, tmp_path):
    builder, first, side, merge = small
    shallow = tmp_path / "shallow"
    builder.git("clone", "-q", "--depth", "1", f"file://{builder.path}", str(shallow))

    with pytest.raises(RetroUnavailableError, match="shallow") as caught:
        open_repository(shallow, merge)
    assert "fetch-depth: 0" in str(caught.value)
    with pytest.raises(RetroUnavailableError, match="not in this clone"):
        open_repository(shallow, side)
    # The full clone of the same history is available.
    full = tmp_path / "full"
    builder.git("clone", "-q", f"file://{builder.path}", str(full))
    assert len(open_repository(full, merge).records()) == 3


def test_a_shallow_entry_that_the_clone_lacks_cuts_nothing(small, tmp_path):
    builder, _, _, merge = small
    absent = "f" * 40
    for name, depth in (("full", []), ("shallow", ["--depth", "1"])):
        target = tmp_path / name
        builder.git("clone", "-q", *depth, f"file://{builder.path}", str(target))
        with (target / ".git" / "shallow").open("a", encoding="ascii") as stream:
            stream.write(absent + "\n")

    # git never walks into a commit that the clone lacks, so the full history counts.
    full = open_repository(tmp_path / "full", merge)
    assert absent in full.shallow_commits()
    assert full.object_types([absent, merge]) == {absent: None, merge: "commit"}
    assert len(full.records()) == 3
    # The boundary that the depth-1 clone holds still cuts the history.
    with pytest.raises(RetroUnavailableError, match="boundary") as caught:
        open_repository(tmp_path / "shallow", merge)
    assert merge[:8] in str(caught.value) and "fetch-depth: 0" in str(caught.value)


def test_a_clone_made_by_date_is_unavailable_and_names_its_boundary(tmp_path):
    # The merge is newer than the cut and its first parent is older, so the
    # clone keeps the merge alone. git can still name the newer side commit in
    # the shallow file without sending it. The reader must name the merge.
    builder = RepoBuilder(tmp_path / "repo")
    builder.commit("Initial commit", when="2026-09-15T02:22:40+05:30")
    builder.branch("side")
    builder.commit(
        "Add a newer side", {"side.txt": "side\n"}, when="2026-12-05T10:00:00+05:30"
    )
    builder.checkout("main")
    builder.commit(
        "Add an older main", {"main.txt": "main\n"}, when="2026-09-20T10:00:00+05:30"
    )
    head = builder.merge("side", "Merge the side", when="2026-12-06T10:00:00+05:30")
    since = tmp_path / "since"
    builder.git(
        "clone", "-q", "--shallow-since=2026-12-01", builder.path.as_uri(), str(since)
    )

    with pytest.raises(RetroUnavailableError, match="boundary") as caught:
        open_repository(since, head)
    assert f"boundary {head[:8]} cuts" in str(caught.value)
    assert "fetch-depth: 0" in str(caught.value)


def test_a_partial_clone_that_lacks_a_tree_or_a_blob_is_unavailable(small, tmp_path):
    builder, _, _, merge = small
    blobless = open_repository(
        partial_clone(builder, "blob:none", tmp_path / "blobs"), merge
    )
    treeless = open_repository(
        partial_clone(builder, "tree:0", tmp_path / "trees"), merge
    )

    # The commits are there, so the history reads. The objects below it may not.
    assert len(treeless.records()) == 3
    assert [entry.path for entry in blobless.entries()] == [
        "README.md",
        "docs/day-71.md",
        "src/pkg/a.py",
        "src/pkg/b.py",
    ]
    with pytest.raises(RetroUnavailableError, match="blob of README.md") as caught:
        blobless.show("README.md")
    assert "without --filter" in str(caught.value)
    with pytest.raises(RetroUnavailableError, match="lacks the tree") as caught:
        treeless.entries()
    assert "without --filter" in str(caught.value)


def test_a_pinned_tree_blob_or_tag_is_a_config_error(small):
    builder, _, _, merge = small
    builder.git("tag", "-a", "-m", "Pinned", "pinned", merge)
    objects = {
        "tree": builder.git("rev-parse", f"{merge}^{{tree}}"),
        "blob": builder.git("rev-parse", f"{merge}:README.md"),
        "tag": builder.git("rev-parse", "pinned"),
    }

    for kind, sha in objects.items():
        with pytest.raises(RetroError, match=f"is a {kind}, not a commit") as caught:
            open_repository(builder.path, sha)
        assert not isinstance(caught.value, RetroUnavailableError), kind


def test_a_host_without_git_is_unavailable(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))

    with pytest.raises(RetroUnavailableError, match="git is not installed"):
        run_git(["--version"])


def test_a_failed_git_command_names_its_exit_code(small):
    builder, *_ = small

    with pytest.raises(GitCommandError, match="exit 128") as caught:
        run_git(["-C", str(builder.path), "cat-file", "-t", "0" * 40])
    assert caught.value.returncode == 128


def test_the_reader_refuses_a_short_or_typed_commit(small):
    builder, *_ = small
    git_dir = locate_git_dir(builder.path)

    with pytest.raises(RetroError, match="40 lowercase hex"):
        PinnedRepository(git_dir, "09ad4e7d")
    with pytest.raises(TypeError):
        PinnedRepository(str(git_dir), "0" * 40)


def test_the_pinned_commit_of_this_repository_reads_with_its_whole_history():
    config = load_config(CONFIG)
    repository = open_repository(CONFIG.parent, config.commit)
    records = repository.records()

    assert records[0].sha == config.commit
    assert len(records) == len({record.sha for record in records})
    assert repository.shallow_commits() == ()
    roots = [record for record in records if not record.parents]
    assert len(roots) == 1 and roots[0].subject == "Initial commit"
    readme = run_git(
        ["-C", str(ROOT), "cat-file", "blob", f"{config.commit}:README.md"]
    )
    assert repository.show("README.md") == readme
    assert set(config.inputs.paths()) <= set(repository.blob_ids())
