"""Read one pinned commit of a git repository through git alone.

The ledger counts the facts of one commit, so it never reads the working
tree. ``open_repository`` finds the git directory that holds a start path.
It checks that the pinned commit is there with its whole history, and it
returns a ``PinnedRepository``. Its methods run git on that directory:

* ``records`` runs ``git log`` once. It returns the SHA, the parents, the
  author time and the subject of each commit that the pinned commit reaches;
* ``entries`` runs ``git ls-tree -r`` once and returns the blobs of the
  pinned tree with their object ids;
* ``show`` runs ``git show <commit>:<path>`` for one blob of that tree.

Each call removes every ``GIT_*`` variable of the caller, so a hook or a
shell cannot point git at another repository. It also turns off replace
refs, lazy fetches and colour. Nothing here reads an author name or an
e-mail address.

A host without git, a start path outside a repository, a pinned commit that
the clone lacks, a shallow clone whose boundary cuts the pinned history and
a partial clone that lacks a tree or a blob of the pinned commit raise
``RetroUnavailableError``: such a host cannot give the facts. A clone from
``actions/checkout`` at its default depth of 1 is such a clone. A pinned
object that is a tree, a blob or a tag is a config error, not a clone error.

The shallow file of a clone made with ``--shallow-since`` or
``--shallow-exclude`` can name a commit that the clone does not hold. git
never walks into such a commit, so it cannot cut the pinned history. Only
the boundary commits that the clone holds are checked.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .retro_config import RetroError, repo_path, require

GIT_TIMEOUT_SECONDS = 300
MAX_BLOB_BYTES = 8 * 1024 * 1024
MAX_SHALLOW_BYTES = 1024 * 1024
# Options that keep the output of git the same for every user configuration.
GIT_OPTIONS = (
    "-c",
    "color.ui=never",
    "-c",
    "log.showSignature=false",
    "-c",
    "core.quotePath=false",
)
FETCH_HINT = (
    "fetch the full history first, for example with fetch-depth: 0 in "
    "actions/checkout or git fetch --unshallow"
)
PARTIAL_HINT = "clone the repository again without --filter"
_SHA = re.compile(r"[0-9a-f]{40}")
_TIME = re.compile(r"-?[0-9]{1,15}")
_FIELD = "\x1f"


class RetroUnavailableError(RetroError):
    """Raised when this host or clone cannot give the facts of the pinned commit."""


class GitCommandError(RetroError):
    """Raised when one git command exits with an error."""

    def __init__(self, command: str, returncode: int, detail: str) -> None:
        super().__init__(f"git {command} failed with exit {returncode}: {detail}")
        self.command = command
        self.returncode = returncode
        self.detail = detail


def git_environment(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the environment of every git call: no ``GIT_*`` of the caller."""

    source = os.environ if base is None else base
    environment = {
        key: value for key, value in source.items() if not key.startswith("GIT_")
    }
    environment.update(
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_OPTIONAL_LOCKS="0",
        LC_ALL="C",
        LANG="C",
    )
    return environment


def run_git(
    arguments: Sequence[str],
    *,
    git_dir: Path | None = None,
    stdin: bytes | None = None,
) -> bytes:
    """Run one git command and return its standard output."""

    command = ["git", *GIT_OPTIONS]
    if git_dir is not None:
        command.append(f"--git-dir={git_dir}")
    command.extend(arguments)
    try:
        done = subprocess.run(
            command,
            input=stdin,
            capture_output=True,
            env=git_environment(),
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as error:
        raise RetroUnavailableError("git is not installed on this host") from error
    except subprocess.TimeoutExpired as error:
        raise RetroError(
            f"git {arguments[0]} ran longer than {GIT_TIMEOUT_SECONDS} seconds"
        ) from error
    if done.returncode != 0:
        lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
        name = next((item for item in arguments if not item.startswith("-")), "")
        raise GitCommandError(name, done.returncode, lines[-1] if lines else "")
    return done.stdout


def locate_git_dir(start: Path) -> Path:
    """Return the absolute git directory of the repository that holds ``start``."""

    if not isinstance(start, Path):
        raise TypeError("start must be pathlib.Path")
    try:
        found = run_git(["-C", str(start), "rev-parse", "--absolute-git-dir"])
    except GitCommandError as error:
        raise RetroUnavailableError(
            f"{start} is not inside a git repository ({error.detail})"
        ) from error
    return Path(found.decode("utf-8", "strict").strip())


@dataclass(frozen=True)
class CommitRecord:
    """One commit: its SHA, its parents, its author time and its subject."""

    sha: str
    parents: tuple[str, ...]
    author_time: int
    subject: str

    @property
    def merge(self) -> bool:
        return len(self.parents) >= 2


@dataclass(frozen=True)
class TreeEntry:
    """One blob of the pinned tree: its mode, its object id and its path."""

    mode: str
    object_id: str
    path: str


def _record(chunk: bytes) -> CommitRecord:
    text = chunk.decode("utf-8", "replace")
    parts = text.split(_FIELD, 3)
    require(len(parts) == 4, "git log gave a record without four fields")
    sha, parents, author_time, subject = parts
    parent_ids = tuple(parents.split())
    require(
        _SHA.fullmatch(sha) is not None
        and all(_SHA.fullmatch(item) for item in parent_ids),
        "git log gave a SHA that is not 40 hex digits",
    )
    require(
        _TIME.fullmatch(author_time) is not None,
        "git log gave an author time that is not an integer",
    )
    return CommitRecord(sha, parent_ids, int(author_time), subject)


class PinnedRepository:
    """The git directory of one clone and one commit in it with its whole history."""

    def __init__(self, git_dir: Path, commit: str) -> None:
        if not isinstance(git_dir, Path):
            raise TypeError("git_dir must be pathlib.Path")
        require(
            type(commit) is str and _SHA.fullmatch(commit) is not None,
            "commit must be a full SHA-1 of 40 lowercase hex digits",
        )
        self.git_dir = git_dir
        self.commit = commit
        self._entries: tuple[TreeEntry, ...] | None = None
        self._check_history()

    def git(self, *arguments: str, stdin: bytes | None = None) -> bytes:
        """Run one git command on this git directory."""

        return run_git(arguments, git_dir=self.git_dir, stdin=stdin)

    def _check_history(self) -> None:
        short = self.commit[:8]
        kind = self.object_types([self.commit])[self.commit]
        if kind is None:
            raise RetroUnavailableError(
                f"the pinned commit {short} is not in this clone. A shallow clone "
                f"lacks it: {FETCH_HINT}"
            )
        # The object is in the clone, so more history cannot help: a bad config.
        require(
            kind == "commit", f"the pinned object {short} is a {kind}, not a commit"
        )
        boundary = self.shallow_commits()
        held = self.object_types(boundary)
        for sha in boundary:
            if held[sha] == "commit" and self._reaches(sha):
                raise RetroUnavailableError(
                    f"this clone is shallow and its boundary {sha[:8]} cuts the "
                    f"history of the pinned commit {short}: {FETCH_HINT}"
                )

    def object_types(self, shas: Sequence[str]) -> dict[str, str | None]:
        """Return the type of each object, or None when this clone lacks it.

        One ``git cat-file --batch-check`` answers for every object. Lazy
        fetches are off, so a partial clone reports its absent objects.
        """

        unique = list(dict.fromkeys(shas))
        if not unique:
            return {}
        require(
            all(_SHA.fullmatch(sha) for sha in unique),
            "an object id must be a full SHA-1",
        )
        output = self.git(
            "cat-file",
            "--batch-check",
            stdin="".join(f"{sha}\n" for sha in unique).encode("ascii"),
        )
        lines = output.decode("ascii", "replace").splitlines()
        require(len(lines) == len(unique), "git cat-file gave a short answer")
        found: dict[str, str | None] = {}
        for sha, line in zip(unique, lines):
            parts = line.split(" ")
            if parts == [sha, "missing"]:
                found[sha] = None
                continue
            require(
                len(parts) == 3 and parts[0] == sha and parts[2].isdigit(),
                f"git cat-file gave a bad line for {sha[:8]}",
            )
            found[sha] = parts[1]
        return found

    def shallow_commits(self) -> tuple[str, ...]:
        """Return the boundary commits of a shallow clone, or nothing."""

        state = self.git("rev-parse", "--is-shallow-repository").strip()
        if state != b"true":
            return ()
        named = Path(self.git("rev-parse", "--git-path", "shallow").decode().strip())
        # git names the file relative to the working directory of the call.
        path = named if named.is_absolute() else Path.cwd() / named
        try:
            with path.open("rb") as stream:
                payload = stream.read(MAX_SHALLOW_BYTES + 1)
        except FileNotFoundError:
            return ()
        require(len(payload) <= MAX_SHALLOW_BYTES, "the shallow file is too large")
        commits = tuple(payload.decode("ascii", "replace").split())
        require(
            all(_SHA.fullmatch(item) for item in commits),
            "the shallow file holds a line that is not a SHA-1",
        )
        return commits

    def _reaches(self, sha: str) -> bool:
        try:
            self.git("merge-base", "--is-ancestor", sha, self.commit)
        except GitCommandError as error:
            if error.returncode == 1:
                return False
            raise
        return True

    def records(self) -> tuple[CommitRecord, ...]:
        """Return every commit that the pinned commit reaches, from ``git log``."""

        output = self.git(
            "log",
            "-z",
            f"--format=%H{_FIELD}%P{_FIELD}%at{_FIELD}%s",
            self.commit,
        )
        records = tuple(_record(chunk) for chunk in output.split(b"\0") if chunk)
        require(
            records and records[0].sha == self.commit,
            "git log did not start at the pinned commit",
        )
        shas = [record.sha for record in records]
        require(len(set(shas)) == len(shas), "git log listed a commit twice")
        return records

    def tree(self) -> str:
        """Return the SHA-1 of the tree of the pinned commit."""

        found = self.git("rev-parse", f"{self.commit}^{{tree}}").decode().strip()
        require(_SHA.fullmatch(found) is not None, "the pinned tree is not a SHA-1")
        return found

    def entries(self) -> tuple[TreeEntry, ...]:
        """Return each blob of the pinned tree, from one ``git ls-tree -r``."""

        if self._entries is None:
            try:
                output = self.git("ls-tree", "-r", "-z", "--full-tree", self.commit)
            except GitCommandError:
                self._require_trees()
                raise
            entries = []
            for chunk in output.split(b"\0"):
                if not chunk:
                    continue
                head, separator, raw_path = chunk.partition(b"\t")
                require(separator == b"\t", "git ls-tree gave an entry without a path")
                mode, kind, object_id = head.decode("ascii").split(" ")
                if kind != "blob":
                    continue
                entries.append(
                    TreeEntry(mode, object_id, raw_path.decode("utf-8", "strict"))
                )
            self._entries = tuple(entries)
        return self._entries

    def _require_trees(self) -> None:
        """Raise an unavailable error when this clone lacks a tree of the pin."""

        tree = self.git("log", "-1", "--format=%T", self.commit).decode().strip()
        require(_SHA.fullmatch(tree) is not None, "the pinned tree is not a SHA-1")
        # With blob:none, the list holds the trees only. "?" marks an absent one.
        listed = self.git(
            "rev-list",
            "--objects",
            "--missing=print",
            "--filter=blob:none",
            "--no-object-names",
            tree,
        )
        lacking = [
            line[1:] for line in listed.decode("ascii").split() if line[:1] == "?"
        ]
        if lacking:
            raise RetroUnavailableError(
                f"this clone lacks the tree {lacking[0][:8]} of the pinned commit "
                f"{self.commit[:8]}, as a partial clone does: {PARTIAL_HINT}"
            )

    def blob_ids(self) -> dict[str, str]:
        return {entry.path: entry.object_id for entry in self.entries()}

    def show(self, path: str) -> bytes:
        """Return the bytes of one blob of the pinned tree, by ``git show``."""

        repo_path(path, "a file of the pinned commit")
        blobs = self.blob_ids()
        require(
            path in blobs,
            f"{path} is not a file of the pinned commit {self.commit[:8]}",
        )
        try:
            payload = self.git("show", "--no-textconv", f"{self.commit}:{path}")
        except GitCommandError as error:
            if self.object_types([blobs[path]])[blobs[path]] is None:
                raise RetroUnavailableError(
                    f"this clone lacks the blob of {path} at the pinned commit "
                    f"{self.commit[:8]}, as a partial clone does: {PARTIAL_HINT}"
                ) from error
            raise
        require(
            len(payload) <= MAX_BLOB_BYTES,
            f"{path} exceeds {MAX_BLOB_BYTES} bytes",
        )
        return payload

    def text(self, path: str) -> str:
        """Return one blob of the pinned tree as strict UTF-8 text."""

        try:
            return self.show(path).decode("utf-8", "strict")
        except UnicodeDecodeError as error:
            raise RetroError(f"{path} is not UTF-8 text") from error


def open_repository(start: Path, commit: str) -> PinnedRepository:
    """Find the repository that holds ``start`` and pin ``commit`` in it."""

    return PinnedRepository(locate_git_dir(start), commit)
