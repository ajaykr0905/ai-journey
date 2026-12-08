"""Independent verification of sealed Day 90 ledgers.

The verifier trusts no number in a report. It checks the field set, the
fixed evidence boundary, the rules and the SHA-256 seal, and it parses the
embedded config. The config file must hold the embedded config. Then the
verifier reads the repository that holds the config file with other git
commands and its own parsers:

* ``git rev-list --topo-order`` lists the commits of the pinned history and
  ``git cat-file --batch`` gives their raw objects. The verifier reads the
  tree, the parents, the author time and the subject from the headers and
  the message itself. A listed commit whose parent is not in the list means
  a shallow or broken clone, and the verifier stops as unavailable;
* the raw tree objects give each blob path and object id, and the raw blobs
  give the input files. A tree or a blob that the clone lacks, as in a
  partial clone, stops the verifier as unavailable;
* dates come from integer arithmetic on the author times;
* the tables, the sections, the sentences, the jobs, the scripts, the
  readiness lists, the subjects and the branch names have parsers of their
  own. The scripts parser reads only a ``[project.scripts]`` table with one
  key on each line;
* the commits that a merge brings come from ancestor bit masks over a
  topological order, not from walks of the graph.

JSON types are compared strictly: an integer never matches a bool. The first
field that differs is named. Last, the report must equal, byte for byte, a
fresh build of the ledger code from its config and the same repository.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from hashlib import sha256
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_json_bytes, loads_strict, read_bounded
from .kernel_launch_verify import KernelLaunchVerificationError, _compare
from .retro_config import RetroConfig, RetroError, parse_config
from .retro_git import (
    FETCH_HINT,
    PARTIAL_HINT,
    RetroUnavailableError,
    locate_git_dir,
    open_repository,
    run_git,
)
from .retro_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    REPORT_FIELDS,
    REPORT_KIND,
    SCHEMA_VERSION,
    build_report,
    rule_mapping,
    seal_report,
)

MAX_REPORT_BYTES = 4 * 1024 * 1024
MAX_OBJECT_BYTES = 8 * 1024 * 1024
# Pinned here independently of the modules that the build uses.
_EPOCH = date(1970, 1, 1).toordinal()
_DIGITS = "0123456789"
_LOWER = "abcdefghijklmnopqrstuvwxyz" + _DIGITS
_ALNUM = _LOWER + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GIT_SPACE = b" \t\r\n"
_RANGE_DAYS = 31
_PR_PREFIX = "Merge pull request #"
_FENCE = "```"
_REPORT_KEYS = frozenset((*REPORT_FIELDS, DIGEST_FIELD))
# The fields that the verifier checks without the repository.
_FIXED_FIELDS = frozenset(
    {
        "schema_version",
        "kind",
        "config",
        "config_sha256",
        "rules",
        "evidence_boundary",
        DIGEST_FIELD,
    }
)


class RetroVerificationError(RetroError):
    """Raised when a report does not reproduce from the pinned repository."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RetroVerificationError(message)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RetroError(message)


def _digest(value: object) -> str:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()


def _is_sha(value: str) -> bool:
    return len(value) == 40 and all(char in "0123456789abcdef" for char in value)


def _run(text: str, start: int) -> str:
    """Return the run of ASCII digits that starts at ``start``."""

    end = start
    while end < len(text) and text[end] in _DIGITS:
        end += 1
    return text[start:end]


# Raw git objects.


class _Objects:
    """The raw objects of one clone, read with ``git cat-file --batch``."""

    def __init__(self, git_dir: Path) -> None:
        self.git_dir = git_dir

    def git(self, *arguments: str, stdin: bytes | None = None) -> bytes:
        return run_git(arguments, git_dir=self.git_dir, stdin=stdin)

    def read(self, ids: Sequence[str]) -> dict[str, tuple[str, bytes] | None]:
        """Return the type and bytes of each object, or None for a missing one."""

        unique = list(dict.fromkeys(ids))
        if not unique:
            return {}
        output = self.git(
            "cat-file", "--batch", stdin="".join(f"{oid}\n" for oid in unique).encode()
        )
        found: dict[str, tuple[str, bytes] | None] = {}
        at = 0
        for oid in unique:
            end = output.find(b"\n", at)
            _check(end >= 0, "git cat-file gave a short answer")
            header = output[at:end].decode("ascii", "replace").split(" ")
            at = end + 1
            if header == [oid, "missing"]:
                found[oid] = None
                continue
            _check(
                len(header) == 3 and header[0] == oid and header[2].isdigit(),
                f"git cat-file gave a bad header for {oid[:8]}",
            )
            size = int(header[2])
            _check(size <= MAX_OBJECT_BYTES, f"object {oid[:8]} is too large")
            body = output[at : at + size]
            _check(
                len(body) == size and output[at + size : at + size + 1] == b"\n",
                f"git cat-file cut the object {oid[:8]}",
            )
            at += size + 1
            found[oid] = (header[1], body)
        _check(at == len(output), "git cat-file gave more than it was asked for")
        return found


def _subject(message: bytes) -> str:
    """Return the first paragraph of a message, its lines joined by spaces."""

    lines = message.split(b"\n")
    index = 0
    while index < len(lines) and not lines[index].rstrip(_GIT_SPACE):
        index += 1
    words = []
    while index < len(lines) and lines[index].rstrip(_GIT_SPACE):
        words.append(lines[index].rstrip(_GIT_SPACE))
        index += 1
    return b" ".join(words).decode("utf-8", "replace")


def _parse_commit(oid: str, raw: bytes) -> dict[str, object]:
    head, separator, message = raw.partition(b"\n\n")
    _check(separator == b"\n\n", f"commit {oid[:8]} has no message break")
    tree = None
    parents: list[str] = []
    author = None
    for line in head.split(b"\n"):
        if line.startswith(b" "):
            continue
        key, _, value = line.partition(b" ")
        text = value.decode("ascii", "replace")
        if key == b"tree":
            _check(tree is None and _is_sha(text), f"commit {oid[:8]} has a bad tree")
            tree = text
        elif key == b"parent":
            _check(_is_sha(text), f"commit {oid[:8]} has a bad parent")
            parents.append(text)
        elif key == b"author":
            _check(author is None, f"commit {oid[:8]} has two authors")
            author = value
        elif key == b"encoding":
            _check(
                value.strip().lower() in (b"utf-8", b"utf8"),
                f"commit {oid[:8]} has an encoding that is not UTF-8",
            )
    _check(tree is not None and author is not None, f"commit {oid[:8]} is broken")
    parts = author.rsplit(b" ", 2)
    stamp = parts[1].decode("ascii", "replace") if len(parts) == 3 else ""
    digits = stamp[1:] if stamp.startswith("-") else stamp
    _check(
        0 < len(digits) <= 15 and all(char in _DIGITS for char in digits),
        f"commit {oid[:8]} has a bad author time",
    )
    return {
        "sha": oid,
        "tree": tree,
        "parents": tuple(parents),
        "time": int(stamp),
        "subject": _subject(message),
    }


def _history(objects: _Objects, commit: str) -> tuple[list[str], dict[str, dict]]:
    """Return the pinned history in topological order and each parsed commit."""

    short = commit[:8]
    first = objects.read([commit])[commit]
    if first is None:
        raise RetroUnavailableError(
            f"the pinned commit {short} is not in this clone. A shallow clone "
            f"lacks it: {FETCH_HINT}"
        )
    _check(first[0] == "commit", f"the pinned object {short} is not a commit")
    order = objects.git("rev-list", "--topo-order", commit).decode("ascii").split()
    _check(
        bool(order) and order[0] == commit and len(set(order)) == len(order),
        "git rev-list did not list the pinned history once from its head",
    )
    raw = objects.read(order)
    commits = {}
    for oid in order:
        item = raw[oid]
        if item is None:
            raise RetroUnavailableError(
                f"this clone lacks the commit {oid[:8]} of the pinned history: "
                f"{FETCH_HINT}"
            )
        _check(item[0] == "commit", f"object {oid[:8]} is not a commit")
        commits[oid] = _parse_commit(oid, item[1])
    for oid, item in commits.items():
        for parent in item["parents"]:
            if parent not in commits:
                raise RetroUnavailableError(
                    f"this clone is shallow or broken: the commit {oid[:8]} of the "
                    f"pinned history {short} lacks its parent {parent[:8]}: "
                    f"{FETCH_HINT}"
                )
    return order, commits


def _blobs(objects: _Objects, tree: str) -> dict[str, str]:
    """Walk the raw tree objects; return each blob path and its object id."""

    found: dict[str, str] = {}
    level = [("", tree)]
    while level:
        raw = objects.read([oid for _, oid in level])
        below = []
        for prefix, oid in level:
            item = raw[oid]
            if item is None:
                raise RetroUnavailableError(
                    f"this clone lacks the tree {oid[:8]}, as a partial clone does: "
                    f"{PARTIAL_HINT}"
                )
            _check(item[0] == "tree", f"object {oid[:8]} is not a tree")
            body = item[1]
            at = 0
            while at < len(body):
                space = body.find(b" ", at)
                nul = body.find(b"\0", space + 1)
                _check(
                    0 < space < nul and nul + 21 <= len(body),
                    f"tree {oid[:8]} is broken",
                )
                mode = body[at:space]
                path = prefix + body[space + 1 : nul].decode("utf-8", "strict")
                child = body[nul + 1 : nul + 21].hex()
                at = nul + 21
                if mode == b"40000":
                    below.append((path + "/", child))
                elif mode != b"160000":
                    found[path] = child
        level = below
    return found


# Dates as whole days since 1970-01-01.


def _offset(text: str) -> int:
    sign = -1 if text[0] == "-" else 1
    return sign * (int(text[1:3]) * 3600 + int(text[4:6]) * 60)


def _iso(day: int) -> str:
    return date.fromordinal(_EPOCH + day).isoformat()


def _stamp(seconds: int, offset: int) -> str:
    day, rest = divmod(seconds + offset, 86400)
    hours, rest = divmod(rest, 3600)
    sign = "-" if offset < 0 else "+"
    zone_hours, zone_minutes = divmod(abs(offset) // 60, 60)
    return (
        f"{_iso(day)}T{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"
        f"{sign}{zone_hours:02d}:{zone_minutes:02d}"
    )


class _Calendar:
    def __init__(self, raw: Mapping) -> None:
        self.offset = _offset(raw["counting"]["utc_offset"])
        self.start = date.fromisoformat(raw["curriculum"]["start"]).toordinal() - _EPOCH
        self.days = raw["curriculum"]["days"]

    def epoch_day(self, seconds: int) -> int:
        return (seconds + self.offset) // 86400

    def day_of(self, epoch_day: int) -> int:
        return epoch_day - self.start + 1

    def epoch_of(self, day: int) -> int:
        return self.start + day - 1


# Text parsers.


def _cells(line: str) -> list[str]:
    body = line.rstrip()
    _check(
        body.startswith("|") and body.endswith("|") and len(body) > 1,
        "a table line must start and end with |",
    )
    return [cell.strip() for cell in body[1:-1].split("|")]


def _rule_cell(cell: str) -> bool:
    inner = cell[1:] if cell.startswith(":") else cell
    inner = inner[:-1] if inner.endswith(":") else inner
    return bool(inner) and set(inner) == {"-"}


def _table(lines: Sequence[str], header: str, label: str) -> dict[int, list[str]]:
    hits = [index for index, line in enumerate(lines) if line.rstrip() == header]
    _check(len(hits) == 1, f"{label} must hold its table header once")
    rule = lines[hits[0] + 1].strip() if hits[0] + 1 < len(lines) else ""
    cells = (
        rule[1:-1].split("|") if len(rule) > 1 and rule[0] == rule[-1] == "|" else []
    )
    _check(
        bool(cells) and all(_rule_cell(cell.strip()) for cell in cells),
        f"{label} has no table separator",
    )
    width = len(_cells(header))
    rows: dict[int, list[str]] = {}
    for line in lines[hits[0] + 2 :]:
        if line[:1] != "|":
            break
        cells = _cells(line)
        first = cells[0]
        _check(len(cells) == width, f"{label} has a row of the wrong width")
        _check(
            0 < len(first) <= 3
            and all(char in _DIGITS for char in first)
            and (first == "0" or first[0] != "0"),
            f"{label} has a row without a day number",
        )
        _check(int(first) not in rows, f"{label} repeats a day")
        rows[int(first)] = cells[1:]
    return rows


def _section(text: str, heading: str) -> list[str]:
    fenced = False
    current: list[str] | None = None
    found = []
    for line in text.split("\n"):
        if line.startswith(_FENCE):
            fenced = not fenced
        elif not fenced and line.startswith("## "):
            current = [] if line == heading else None
            if current is not None:
                found.append(current)
            continue
        if current is not None:
            current.append(line)
    _check(len(found) == 1, f"the heading {heading!r} must be there once")
    return found[0]


def _heading(line: str) -> bool:
    run = len(line) - len(line.lstrip("#"))
    return 1 <= run <= 6 and (len(line) == run or line[run] == " ")


def _sentences(paragraph: str, phrase: str) -> list[str]:
    found = []
    start = paragraph.find(phrase)
    while start >= 0:
        end = None
        for at in range(start + len(phrase), len(paragraph)):
            if paragraph[at] != ".":
                continue
            after = paragraph[at + 1 : at + 3]
            if after[:1] in ("", " "):
                end = at + 1
            elif after[:1] == '"' and after[1:2] in ("", " "):
                end = at + 2
            if end is not None:
                break
        _check(end is not None, "a gap sentence has no end")
        found.append(paragraph[start:end])
        start = paragraph.find(phrase, end)
    return found


def _gaps(text: str, path: str, phrase: str) -> dict[str, object]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    paragraph: list[str] = []
    fenced = False

    def close() -> None:
        if paragraph:
            sections[-1][1].extend(_sentences(" ".join(paragraph), phrase))
            paragraph.clear()

    for line in text.split("\n"):
        if line.startswith(_FENCE):
            close()
            fenced = not fenced
        elif fenced:
            continue
        elif line.startswith("## "):
            close()
            sections.append((line[3:].strip(), []))
        elif not line.strip() or _heading(line):
            close()
        else:
            paragraph.append(line.strip())
    close()
    kept = [
        {"section": title, "sentences": found} for title, found in sections if found
    ]
    titles = [item["section"] for item in kept]
    _check(len(set(titles)) == len(titles), "the README repeats a section title")
    return {
        "path": path,
        "phrase": phrase,
        "sentences": sum(len(item["sentences"]) for item in kept),
        "sections": kept,
    }


def _jobs(text: str) -> int:
    inside = False
    count = 0
    for line in text.split("\n"):
        if not inside:
            inside = line.rstrip() == "jobs:"
            continue
        if line and line[0] not in " \t#":
            break
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 2 and stripped and not stripped.startswith("#"):
            count += 1
    return count


def _scripts(text: str) -> int:
    inside = False
    count = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("["):
            inside = stripped == "[project.scripts]"
        elif inside and stripped and not stripped.startswith("#"):
            _check("=" in stripped, "a line of [project.scripts] has no '='")
            count += 1
    return count


def _readiness(payload: bytes) -> dict[str, int]:
    data = json.loads(payload.decode("utf-8"))
    _check(isinstance(data, dict), "the readiness file is not an object")
    return {key: len(data[key]) for key in sorted(data)}


def _pull_request(subject: str) -> tuple[int, str] | None:
    if not subject.startswith(_PR_PREFIX):
        return None
    rest = subject[len(_PR_PREFIX) :]
    number = _run(rest, 0)
    if not 1 <= len(number) <= 7 or number[0] == "0":
        return None
    rest = rest[len(number) :]
    if not rest.startswith(" from "):
        return None
    owner, slash, branch = rest[6:].partition("/")
    if not (
        slash
        and 1 <= len(owner) <= 39
        and owner[0] in _ALNUM
        and all(char in _ALNUM or char == "-" for char in owner)
        and 1 <= len(branch) <= 200
        and not any(char.isspace() for char in branch)
    ):
        return None
    return int(number), branch


def _branch_days(branch: str) -> list[int]:
    days: set[int] = set()
    for at in range(len(branch)):
        if at and branch[at - 1] in _LOWER:
            continue
        if branch.startswith("day-", at):
            run = _run(branch, at + 4)
            if 1 <= len(run) <= 3:
                days.add(int(run))
        elif branch.startswith("days-", at):
            first = _run(branch, at + 5)
            middle = at + 5 + len(first)
            if 1 <= len(first) <= 3 and branch.startswith("-", middle):
                last = _run(branch, middle + 1)
                low, high = int(first), int(last or "0")
                if 1 <= len(last) <= 3 and low <= high <= low + _RANGE_DAYS:
                    days.update(range(low, high + 1))
    return sorted(days)


def _subject_days(subjects: Iterable[str]) -> list[int]:
    days: set[int] = set()
    for subject in subjects:
        at = subject.find("Day ")
        while at >= 0:
            if not at or subject[at - 1] not in _ALNUM:
                run = _run(subject, at + 4)
                if 1 <= len(run) <= 3:
                    days.add(int(run))
            at = subject.find("Day ", at + 1)
    return sorted(days)


# The parts of the ledger.


def _history_part(
    calendar: _Calendar, commits: Mapping[str, dict], day_of: Mapping[str, int]
) -> dict[str, object]:
    merges = {oid for oid, item in commits.items() if len(item["parents"]) > 1}
    per_day: dict[int, int] = {}
    merge_day: dict[int, int] = {}
    for oid, epoch_day in day_of.items():
        per_day[epoch_day] = per_day.get(epoch_day, 0) + 1
        if oid in merges:
            merge_day[epoch_day] = merge_day.get(epoch_day, 0) + 1
    ordered = sorted(commits.values(), key=lambda item: (item["time"], item["sha"]))
    first, last = ordered[0], ordered[-1]

    def point(item: Mapping) -> dict[str, object]:
        epoch_day = day_of[item["sha"]]
        return {
            "sha": item["sha"],
            "date": _iso(epoch_day),
            "day": calendar.day_of(epoch_day),
        }

    low = min(calendar.epoch_of(0), day_of[first["sha"]])
    high = max(calendar.epoch_of(calendar.days), day_of[last["sha"]])
    listing = [
        {
            "date": _iso(epoch_day),
            "day": calendar.day_of(epoch_day),
            "commits": per_day.get(epoch_day, 0),
            "merge_commits": merge_day.get(epoch_day, 0),
        }
        for epoch_day in range(low, high + 1)
    ]
    days = [calendar.day_of(epoch_day) for epoch_day in day_of.values()]
    return {
        "commits": len(commits),
        "non_merge_commits": len(commits) - len(merges),
        "merge_commits": len(merges),
        "pull_request_merges": sum(
            _pull_request(commits[oid]["subject"]) is not None for oid in merges
        ),
        "root_commits": sum(not item["parents"] for item in commits.values()),
        "first_commit": point(first),
        "last_commit": point(last),
        "dates": listing,
        "dates_with_commits": sum(1 for item in listing if item["commits"]),
        "days_without_commits": [
            day
            for day in range(1, calendar.days + 1)
            if not per_day.get(calendar.epoch_of(day))
        ],
        "commits_before_curriculum": sum(1 for day in days if day < 1),
        "commits_in_curriculum": sum(1 for day in days if 1 <= day <= calendar.days),
        "commits_after_curriculum": sum(1 for day in days if day > calendar.days),
    }


def _day_part(
    calendar: _Calendar,
    progress: Mapping[int, list[str]],
    daily: Mapping[int, list[str]],
    per_day: Mapping[int, int],
) -> list[dict[str, object]]:
    for rows in (progress, daily):
        _check(
            all(0 <= day <= calendar.days for day in rows),
            "a table names a day outside the plan",
        )
    days = []
    for day in range(calendar.days + 1):
        status = progress.get(day)
        mapped = daily.get(day)
        kinds = {
            (True, True): "both",
            (True, False): "progress",
            (False, True): "daily_map",
            (False, False): "neither",
        }
        days.append(
            {
                "day": day,
                "date": _iso(calendar.epoch_of(day)),
                "commits": per_day.get(calendar.epoch_of(day), 0),
                "rows": kinds[(status is not None, mapped is not None)],
                "daily_map_date": mapped[0] if mapped else None,
                "daily_map_focus": mapped[1] if mapped else None,
                "progress_status": status[0] if status else None,
            }
        )
    return days


def _rows_part(days: Sequence[Mapping]) -> dict[str, object]:
    def kind(name: str) -> list[int]:
        return [item["day"] for item in days if item["rows"] == name]

    progress = [item["day"] for item in days if item["progress_status"] is not None]
    daily = [item["day"] for item in days if item["daily_map_date"] is not None]
    return {
        "days": len(days),
        "progress_rows": len(progress),
        "daily_map_rows": len(daily),
        "both": kind("both"),
        "progress_only": kind("progress"),
        "daily_map_only": kind("daily_map"),
        "neither": kind("neither"),
        "days_without_progress_row": len(days) - len(progress),
        "days_without_daily_map_row": len(days) - len(daily),
        "progress_last_day": progress[-1] if progress else None,
        "daily_map_last_day": daily[-1] if daily else None,
        "daily_map_dates_off_rule": [
            item["day"]
            for item in days
            if item["daily_map_date"] not in (None, item["date"])
        ],
    }


def _phase_part(raw: Mapping, days: Sequence[Mapping]) -> list[dict[str, object]]:
    phases = []
    for phase in raw["phases"]:
        part = days[phase["first_day"] : phase["last_day"] + 1]
        counts = {
            name: sum(1 for item in part if item["rows"] == name)
            for name in ("both", "progress", "daily_map", "neither")
        }
        phases.append(
            {
                "key": phase["key"],
                "title": phase["title"],
                "first_day": phase["first_day"],
                "last_day": phase["last_day"],
                "first_date": part[0]["date"],
                "last_date": part[-1]["date"],
                "days": len(part),
                "both": counts["both"],
                "progress_only": counts["progress"],
                "daily_map_only": counts["daily_map"],
                "neither": counts["neither"],
                "neither_days": [
                    item["day"] for item in part if item["rows"] == "neither"
                ],
                "commits": sum(item["commits"] for item in part),
            }
        )
    return phases


def _bits(mask: int) -> Iterable[int]:
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _pull_part(
    raw: Mapping,
    calendar: _Calendar,
    order: Sequence[str],
    commits: Mapping[str, dict],
    day_of: Mapping[str, int],
) -> dict[str, object]:
    upward = list(reversed(order))
    index = {oid: position for position, oid in enumerate(upward)}
    reach: list[int] = []
    plain = 0
    for position, oid in enumerate(upward):
        mask = 1 << position
        for parent in commits[oid]["parents"]:
            mask |= reach[index[parent]]
        reach.append(mask)
        if len(commits[oid]["parents"]) < 2:
            plain |= 1 << position
    chain = [order[0]]
    while commits[chain[-1]]["parents"]:
        chain.append(commits[chain[-1]]["parents"][0])
    chain.reverse()
    merges = []
    for oid in order:
        item = commits[oid]
        parsed = _pull_request(item["subject"])
        if len(item["parents"]) > 1 and parsed is not None:
            brought = reach[index[oid]] & ~reach[index[item["parents"][0]]]
            merges.append((oid, parsed, brought))
    first = raw["counting"]["pull_request_days"]["first"]
    last = raw["counting"]["pull_request_days"]["last"]
    entries = []
    for oid, (number, branch), brought in merges:
        inner = [upward[bit] for bit in _bits(brought & plain)]
        named = _branch_days(branch)
        mentioned = _subject_days(commits[sha]["subject"] for sha in inner)
        if not [day for day in named + mentioned if first <= day <= last]:
            continue
        bit = 1 << index[oid]
        holders = sorted(
            (commits[other]["time"], other_number)
            for other, (other_number, _), other_brought in merges
            if other != oid and other_brought & bit
        )
        main = next(link for link in chain if reach[index[link]] & bit)
        when = sorted(day_of[sha] for sha in inner)
        entries.append(
            {
                "number": number,
                "branch": branch,
                "sha": oid,
                "merged_at": _stamp(commits[oid]["time"], calendar.offset),
                "first_parent": oid in chain,
                "through": [other for _, other in holders],
                "main_commit": main,
                "reached_main_on": _iso(day_of[main]),
                "non_merge_commits": len(inner),
                "first_commit_date": _iso(when[0]) if when else None,
                "last_commit_date": _iso(when[-1]) if when else None,
                "branch_days": named,
                "subject_days": mentioned,
            }
        )
    entries.sort(key=lambda item: item["number"])
    days = []
    for day in range(first, last + 1):
        named = [item for item in entries if day in item["branch_days"]]
        reached = sorted(item["reached_main_on"] for item in named)
        behind = None
        if reached:
            behind = date.fromisoformat(reached[0]).toordinal() - (
                _EPOCH + calendar.epoch_of(day)
            )
        days.append(
            {
                "day": day,
                "date": _iso(calendar.epoch_of(day)),
                "branch_prs": [item["number"] for item in named],
                "inferred_prs": [
                    item["number"]
                    for item in entries
                    if day in item["subject_days"] and day not in item["branch_days"]
                ],
                "reached_main_on": reached[0] if reached else None,
                "days_behind": behind,
            }
        )
    return {"first_day": first, "last_day": last, "merges": entries, "days": days}


def _head_part(
    raw: Mapping, blobs: Mapping[str, str], texts: Mapping[str, bytes]
) -> dict[str, object]:
    inputs = raw["inputs"]
    files = {}
    for key, rule in raw["counting"]["file_counts"].items():
        count = 0
        for path in blobs:
            parts = path.split("/")
            if (
                "/".join(parts[:-1]) == rule["directory"]
                and parts[-1].startswith(rule["prefix"])
                and parts[-1].endswith(rule["suffix"])
            ):
                count += 1
        files[key] = count
    return {
        "tracked_files": len(blobs),
        "files": files,
        "ci_jobs": _jobs(texts[inputs["workflow"]["path"]].decode("utf-8")),
        "console_scripts": _scripts(texts[inputs["pyproject"]["path"]].decode("utf-8")),
        "readiness_entries": _readiness(texts[inputs["readiness"]["path"]]),
    }


def _summary(
    history: Mapping, rows: Mapping, pulls: Mapping, gaps: Mapping
) -> dict[str, object]:
    late = [item for item in pulls["days"] if item["days_behind"]]
    late = [item for item in late if item["days_behind"] > 0]
    most = max([item["days_behind"] for item in late] or [0])
    return {
        "commits": history["commits"],
        "non_merge_commits": history["non_merge_commits"],
        "merge_commits": history["merge_commits"],
        "pull_request_merges": history["pull_request_merges"],
        "first_commit_date": history["first_commit"]["date"],
        "first_commit_day": history["first_commit"]["day"],
        "dates_with_commits": history["dates_with_commits"],
        "curriculum_days_without_commits": len(history["days_without_commits"]),
        "commits_in_curriculum": history["commits_in_curriculum"],
        "commits_after_curriculum": history["commits_after_curriculum"],
        "days": rows["days"],
        "days_with_both_rows": len(rows["both"]),
        "days_with_progress_row_only": len(rows["progress_only"]),
        "days_with_daily_map_row_only": len(rows["daily_map_only"]),
        "days_with_neither_row": len(rows["neither"]),
        "pull_request_days": len(pulls["days"]),
        "pull_request_days_with_branch_pr": len(
            [item for item in pulls["days"] if item["branch_prs"]]
        ),
        "pull_request_days_reached_main_late": len(late),
        "most_days_behind": most,
        "most_days_behind_days": [
            item["day"] for item in late if item["days_behind"] == most
        ],
        "open_gap_sentences": gaps["sentences"],
        "open_gap_sections": len(gaps["sections"]),
    }


def _recompute(raw: Mapping, start: Path) -> dict[str, object]:
    """Rebuild every part of the ledger with the code of this module."""

    objects = _Objects(locate_git_dir(start))
    commit = raw["commit"]
    order, commits = _history(objects, commit)
    calendar = _Calendar(raw)
    day_of = {oid: calendar.epoch_day(item["time"]) for oid, item in commits.items()}
    pinned = commits[commit]
    blobs = _blobs(objects, pinned["tree"])
    inputs = raw["inputs"]
    paths = sorted({item["path"] for item in inputs.values()})
    missing = [path for path in paths if path not in blobs]
    _check(not missing, f"the pinned tree lacks the input files {missing}")
    read = objects.read([blobs[path] for path in paths])
    texts = {}
    for path in paths:
        item = read[blobs[path]]
        if item is None:
            raise RetroUnavailableError(
                f"this clone lacks the blob of {path}, as a partial clone does: "
                f"{PARTIAL_HINT}"
            )
        _check(item[0] == "blob", f"{path} is not a blob")
        texts[path] = item[1]
    history = _history_part(calendar, commits, day_of)
    per_day: dict[int, int] = {}
    for epoch_day in day_of.values():
        per_day[epoch_day] = per_day.get(epoch_day, 0) + 1
    progress = _table(
        texts[inputs["progress"]["path"]].decode("utf-8").split("\n"),
        inputs["progress"]["header"],
        inputs["progress"]["path"],
    )
    daily = _table(
        _section(
            texts[inputs["daily_map"]["path"]].decode("utf-8"),
            inputs["daily_map"]["heading"],
        ),
        inputs["daily_map"]["header"],
        inputs["daily_map"]["path"],
    )
    days = _day_part(calendar, progress, daily, per_day)
    rows = _rows_part(days)
    pulls = _pull_part(raw, calendar, order, commits, day_of)
    gaps = _gaps(
        texts[inputs["gaps"]["path"]].decode("utf-8"),
        inputs["gaps"]["path"],
        inputs["gaps"]["phrase"],
    )
    return {
        "commit": {
            "sha": commit,
            "tree": pinned["tree"],
            "parents": list(pinned["parents"]),
            "date": _iso(day_of[commit]),
            "day": calendar.day_of(day_of[commit]),
            "input_blobs": {path: blobs[path] for path in paths},
        },
        "history": history,
        "days": days,
        "rows": rows,
        "phases": _phase_part(raw, days),
        "pull_requests": pulls,
        "head": _head_part(raw, blobs, texts),
        "gaps": gaps,
        "summary": _summary(history, rows, pulls, gaps),
    }


def _verify(report: Mapping[str, object], config: RetroConfig, start: Path) -> None:
    _require(
        type(report["schema_version"]) is int
        and report["schema_version"] == SCHEMA_VERSION,
        "unsupported report schema_version",
    )
    _require(report["kind"] == REPORT_KIND, f"report kind is not {REPORT_KIND}")
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    _require(
        report[DIGEST_FIELD] == _digest(unsigned),
        "report digest does not match its content",
    )
    _compare(dict(EVIDENCE_BOUNDARY), report["evidence_boundary"], "evidence_boundary")
    _compare(rule_mapping(), report["rules"], "rules")
    try:
        embedded = parse_config(report["config"])
    except (RetroError, ValueError, TypeError) as error:
        raise RetroVerificationError(f"embedded config is invalid: {error}") from error
    _compare(embedded.to_mapping(), report["config"], "config")
    _require(config == embedded, "report was not built from this config")
    _require(
        report["config_sha256"] == _digest(report["config"]),
        "config_sha256 does not match the config",
    )
    try:
        expected = _recompute(report["config"], start)
    except RetroUnavailableError:
        raise
    except (ValueError, KeyError, TypeError, IndexError) as error:
        # RetroError is a ValueError. The report was read, so this is a rejection.
        raise RetroVerificationError(
            f"the independent reader cannot rebuild the report: {error}"
        ) from error
    _check(
        set(expected) | _FIXED_FIELDS == _REPORT_KEYS,
        "the verifier does not cover every field of the report",
    )
    for name, value in expected.items():
        _compare(value, report[name], name)
    try:
        rebuilt = seal_report(
            build_report(embedded, open_repository(start, embedded.commit))
        )
    except RetroUnavailableError:
        raise
    except RetroError as error:
        # The parts above lack some loader checks of the ledger, so a crafted
        # report can match them and still fail here. It is a rejection.
        raise RetroVerificationError(
            f"the repository does not rebuild the report: {error}"
        ) from error
    _require(
        canonical_json_bytes(rebuilt) == canonical_json_bytes(dict(report)),
        "report differs from a fresh build of its config",
    )


def verify_report(report: object, *, config: RetroConfig, start: Path) -> RetroConfig:
    """Return the config only if every field reproduces from the repository.

    ``start`` is a path in the repository, for example the directory of the
    config file.
    """

    if type(config) is not RetroConfig:
        raise TypeError("config must be RetroConfig")
    if not isinstance(start, Path):
        raise TypeError("start must be pathlib.Path")
    if not isinstance(report, Mapping) or set(report) != _REPORT_KEYS:
        raise RetroVerificationError("report fields do not match the schema")
    try:
        _verify(report, config, start)
    except KernelLaunchVerificationError as error:
        raise RetroVerificationError(str(error)) from error
    return config


def load_report(path: Path, *, config: RetroConfig, start: Path) -> dict[str, object]:
    """Load canonical report bytes and verify every field.

    A file that cannot be read raises ``RetroError``. A file that was read
    but is not a canonical, reproducible report raises
    ``RetroVerificationError``.
    """

    try:
        payload = read_bounded(path, limit=MAX_REPORT_BYTES, label="report")
    except KernelLaunchError as error:
        raise RetroError(str(error)) from error
    try:
        report = loads_strict(payload, label="report")
    except KernelLaunchError as error:
        raise RetroVerificationError(str(error)) from error
    _require(type(report) is dict, "report must be a JSON object")
    _require(
        payload == canonical_json_bytes(report) + b"\n",
        "report bytes are not canonical JSON",
    )
    verify_report(report, config=config, start=start)
    return report
