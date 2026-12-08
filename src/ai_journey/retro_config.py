"""Strict loader of the Day 90 retrospective config.

``config/day-90-retrospective.json`` pins what the ledger counts:

* the commit, by its full SHA-1, so later commits change no number;
* the curriculum: its start date and its length in days. Day N is the start
  date plus N - 1 days, so Day 0 is the day before the start;
* the inputs: repo-relative files of that commit, each with the table
  header, the heading or the phrase that the ledger looks for;
* the counting rules: the commit date to use, its UTC offset, the days of
  the pull request map, and the directory, prefix and suffix of each file
  count;
* the phases: declared ranges of days that cover Day 0 to the last day
  without a gap. The repository does not define phases, so they are this
  config's grouping.

``load_config`` refuses a missing or unknown field at every level, a path
that is absolute or holds ``.`` or ``..``, an offset that is not +HH:MM or
-HH:MM, a commit that is not 40 lowercase hex digits, a table header that
does not name its columns, and phases that leave a gap or overlap.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta, timezone
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields as _plan_fields

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
MAX_DAYS = 366
DATE_RULE = "author"
# The cells that the ledger reads by position must have these names.
PROGRESS_COLUMNS = ("Day", "Code status")
DAILY_MAP_COLUMNS = ("Day", "Date", "Focus")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_OFFSET = re.compile(r"([+-])([0-9]{2}):([0-9]{2})")
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_COUNT_KEY = re.compile(r"[a-z][a-z0-9_]{0,39}")
_PART = re.compile(r"[A-Za-z0-9._-]{1,100}")
_AFFIX = re.compile(r"[A-Za-z0-9._-]{0,40}")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "commit",
    "curriculum",
    "inputs",
    "counting",
    "phases",
}
_CURRICULUM_FIELDS = {"start", "days"}
_INPUT_FIELDS = {
    "progress",
    "daily_map",
    "gaps",
    "workflow",
    "pyproject",
    "readiness",
}
_COUNTING_FIELDS = {"date", "utc_offset", "pull_request_days", "file_counts"}
_RANGE_FIELDS = {"first", "last"}
_FILE_COUNT_FIELDS = {"directory", "prefix", "suffix"}
_PHASE_FIELDS = {"key", "first_day", "last_day", "title"}


class RetroError(ValueError):
    """Raised when a retrospective input, run or report breaks its contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RetroError(message)


def _fields(value: object, expected: set[str], label: str) -> Mapping:
    try:
        return _plan_fields(value, expected, label)
    except KernelLaunchError as error:
        raise RetroError(str(error)) from error


def _text(value: object, name: str, limit: int) -> str:
    require(
        type(value) is str
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.isascii()
        and value.isprintable(),
        f"{name} must be printable ASCII text of at most {limit} characters",
    )
    return value


def _slug(value: object, name: str) -> str:
    require(
        type(value) is str and _SLUG.fullmatch(value) is not None,
        f"{name} must be a lowercase slug",
    )
    return value


def _day(value: object, name: str, last: int) -> int:
    require(
        type(value) is int and 0 <= value <= last,
        f"{name} must be an integer day in [0, {last}]",
    )
    return value


def repo_path(value: object, name: str) -> str:
    """Return a POSIX path inside the repository, or refuse it."""

    require(
        type(value) is str
        and 0 < len(value) <= 200
        and all(
            _PART.fullmatch(part) is not None and part not in (".", "..")
            for part in value.split("/")
        ),
        f"{name} must be a repo-relative path of plain parts, such as docs/a.md",
    )
    return value


def table_cells(line: str) -> tuple[str, ...]:
    """Split one Markdown table line into its stripped cells."""

    require(
        type(line) is str
        and line.startswith("|")
        and line.rstrip().endswith("|")
        and len(line.rstrip()) > 1,
        "a table line must start and end with |",
    )
    return tuple(cell.strip() for cell in line.rstrip()[1:-1].split("|"))


@dataclass(frozen=True)
class Curriculum:
    """The start date of Day 1 and the number of days of the plan."""

    start: str
    days: int

    def __post_init__(self) -> None:
        require(
            type(self.start) is str and _DATE.fullmatch(self.start) is not None,
            "curriculum start must be a YYYY-MM-DD date",
        )
        try:
            date.fromisoformat(self.start)
        except ValueError as error:
            raise RetroError("curriculum start is not a calendar date") from error
        require(
            type(self.days) is int and 1 <= self.days <= MAX_DAYS,
            f"curriculum days must be an integer in [1, {MAX_DAYS}]",
        )

    @property
    def start_date(self) -> date:
        return date.fromisoformat(self.start)

    def date_of(self, day: int) -> date:
        """Return the date of Day ``day``: the start date plus ``day - 1`` days."""

        return self.start_date + timedelta(days=day - 1)

    def day_of(self, when: date) -> int:
        """Return the curriculum day of a date; Day 0 is the day before the start."""

        return (when - self.start_date).days + 1

    def to_mapping(self) -> dict[str, object]:
        return {"start": self.start, "days": self.days}


@dataclass(frozen=True)
class TableInput:
    """A table of one file of the commit, found by its exact header line."""

    path: str
    header: str

    def __post_init__(self) -> None:
        repo_path(self.path, "progress path")
        _text(self.header, "progress header", 200)
        cells = table_cells(self.header)
        require(
            cells[: len(PROGRESS_COLUMNS)] == PROGRESS_COLUMNS,
            f"progress header must start with the columns {list(PROGRESS_COLUMNS)}",
        )

    @property
    def width(self) -> int:
        return len(table_cells(self.header))

    def to_mapping(self) -> dict[str, str]:
        return {"path": self.path, "header": self.header}


@dataclass(frozen=True)
class SectionTableInput:
    """A table, found by its exact header, in the section of an exact heading.

    The section starts at the heading line and ends at the next level-2
    heading.
    """

    path: str
    heading: str
    header: str

    def __post_init__(self) -> None:
        repo_path(self.path, "daily map path")
        _text(self.heading, "daily map heading", 120)
        require(
            self.heading.startswith("## ") and len(self.heading) > 3,
            "daily map heading must be a level-2 heading that starts with '## '",
        )
        _text(self.header, "daily map header", 200)
        require(
            table_cells(self.header) == DAILY_MAP_COLUMNS,
            f"daily map header must have the columns {list(DAILY_MAP_COLUMNS)}",
        )

    def to_mapping(self) -> dict[str, str]:
        return {"path": self.path, "heading": self.heading, "header": self.header}


@dataclass(frozen=True)
class PhraseInput:
    """The sentences of one file that start with a phrase."""

    path: str
    phrase: str

    def __post_init__(self) -> None:
        repo_path(self.path, "gaps path")
        _text(self.phrase, "gaps phrase", 80)

    def to_mapping(self) -> dict[str, str]:
        return {"path": self.path, "phrase": self.phrase}


@dataclass(frozen=True)
class FileInput:
    """One file of the commit, read whole."""

    path: str

    def __post_init__(self) -> None:
        repo_path(self.path, "input path")

    def to_mapping(self) -> dict[str, str]:
        return {"path": self.path}


@dataclass(frozen=True)
class Inputs:
    """The repo-relative files of the pinned commit that the ledger reads."""

    progress: TableInput
    daily_map: SectionTableInput
    gaps: PhraseInput
    workflow: FileInput
    pyproject: FileInput
    readiness: FileInput

    def __post_init__(self) -> None:
        for name, kind in (
            ("progress", TableInput),
            ("daily_map", SectionTableInput),
            ("gaps", PhraseInput),
            ("workflow", FileInput),
            ("pyproject", FileInput),
            ("readiness", FileInput),
        ):
            require(
                type(getattr(self, name)) is kind, f"{name} must be {kind.__name__}"
            )

    def paths(self) -> tuple[str, ...]:
        """Return each input path once, sorted."""

        return tuple(
            sorted(
                {
                    self.progress.path,
                    self.daily_map.path,
                    self.gaps.path,
                    self.workflow.path,
                    self.pyproject.path,
                    self.readiness.path,
                }
            )
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "progress": self.progress.to_mapping(),
            "daily_map": self.daily_map.to_mapping(),
            "gaps": self.gaps.to_mapping(),
            "workflow": self.workflow.to_mapping(),
            "pyproject": self.pyproject.to_mapping(),
            "readiness": self.readiness.to_mapping(),
        }


@dataclass(frozen=True)
class FileCount:
    """The blobs directly in one directory with a name prefix and suffix."""

    key: str
    directory: str
    prefix: str
    suffix: str

    def __post_init__(self) -> None:
        require(
            type(self.key) is str and _COUNT_KEY.fullmatch(self.key) is not None,
            "a file count key must be lowercase letters, digits and underscores",
        )
        repo_path(self.directory, f"{self.key} directory")
        for name in ("prefix", "suffix"):
            value = getattr(self, name)
            require(
                type(value) is str and _AFFIX.fullmatch(value) is not None,
                f"{self.key} {name} must be at most 40 plain path characters",
            )
        require(self.suffix != "", f"{self.key} suffix must not be empty")

    def to_mapping(self) -> dict[str, str]:
        return {
            "directory": self.directory,
            "prefix": self.prefix,
            "suffix": self.suffix,
        }


@dataclass(frozen=True)
class Counting:
    """The counting rules: the commit date, its offset and the counted ranges."""

    date: str
    utc_offset: str
    first_pull_request_day: int
    last_pull_request_day: int
    file_counts: tuple[FileCount, ...]

    def __post_init__(self) -> None:
        require(self.date == DATE_RULE, f"counting date must be {DATE_RULE!r}")
        match = (
            _OFFSET.fullmatch(self.utc_offset) if type(self.utc_offset) is str else None
        )
        require(match is not None, "utc_offset must be +HH:MM or -HH:MM")
        hours, minutes = int(match.group(2)), int(match.group(3))
        require(
            minutes < 60 and hours * 60 + minutes <= 14 * 60,
            "utc_offset must be at most 14:00 from UTC",
        )
        for name in ("first_pull_request_day", "last_pull_request_day"):
            require(
                type(getattr(self, name)) is int and getattr(self, name) >= 0,
                f"{name} must be a nonnegative integer",
            )
        require(
            self.first_pull_request_day <= self.last_pull_request_day,
            "pull_request_days first must not exceed last",
        )
        require(
            type(self.file_counts) is tuple
            and self.file_counts
            and all(type(item) is FileCount for item in self.file_counts),
            "file_counts must be a nonempty tuple of FileCount",
        )
        keys = [item.key for item in self.file_counts]
        require(keys == sorted(set(keys)), "file count keys must be sorted and unique")

    @property
    def offset_seconds(self) -> int:
        sign = -1 if self.utc_offset[0] == "-" else 1
        return sign * (int(self.utc_offset[1:3]) * 3600 + int(self.utc_offset[4:]) * 60)

    @property
    def zone(self) -> timezone:
        return timezone(timedelta(seconds=self.offset_seconds))

    def to_mapping(self) -> dict[str, object]:
        return {
            "date": self.date,
            "utc_offset": self.utc_offset,
            "pull_request_days": {
                "first": self.first_pull_request_day,
                "last": self.last_pull_request_day,
            },
            "file_counts": {item.key: item.to_mapping() for item in self.file_counts},
        }


@dataclass(frozen=True)
class Phase:
    """One declared range of days, with a short title."""

    key: str
    first_day: int
    last_day: int
    title: str

    def __post_init__(self) -> None:
        _slug(self.key, "a phase key")
        _day(self.first_day, f"{self.key} first_day", MAX_DAYS)
        _day(self.last_day, f"{self.key} last_day", MAX_DAYS)
        require(
            self.first_day <= self.last_day,
            f"{self.key} first_day must not exceed last_day",
        )
        _text(self.title, f"{self.key} title", 120)

    def to_mapping(self) -> dict[str, object]:
        return {
            "key": self.key,
            "first_day": self.first_day,
            "last_day": self.last_day,
            "title": self.title,
        }


@dataclass(frozen=True)
class RetroConfig:
    """The Day 90 ledger inputs: the commit, the plan, the files and the rules."""

    name: str
    statement: str
    commit: str
    curriculum: Curriculum
    inputs: Inputs
    counting: Counting
    phases: tuple[Phase, ...]

    def __post_init__(self) -> None:
        _slug(self.name, "config name")
        _text(self.statement, "statement", 600)
        require(
            type(self.commit) is str and _COMMIT.fullmatch(self.commit) is not None,
            "commit must be a full SHA-1 of 40 lowercase hex digits",
        )
        require(type(self.curriculum) is Curriculum, "curriculum must be Curriculum")
        require(type(self.inputs) is Inputs, "inputs must be Inputs")
        require(type(self.counting) is Counting, "counting must be Counting")
        days = self.curriculum.days
        require(
            self.counting.first_pull_request_day >= 1
            and self.counting.last_pull_request_day <= days,
            f"pull_request_days must lie in [1, {days}]",
        )
        require(
            type(self.phases) is tuple
            and self.phases
            and all(type(item) is Phase for item in self.phases),
            "phases must be a nonempty tuple of Phase",
        )
        keys = [item.key for item in self.phases]
        require(len(set(keys)) == len(keys), "phase keys must not repeat")
        expected = 0
        for phase in self.phases:
            require(
                phase.first_day == expected,
                f"phase {phase.key} must start at Day {expected}: phases must "
                "cover the days in order without a gap or an overlap",
            )
            expected = phase.last_day + 1
        require(
            expected == days + 1,
            f"the phases must end at the last day, Day {days}",
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "commit": self.commit,
            "curriculum": self.curriculum.to_mapping(),
            "inputs": self.inputs.to_mapping(),
            "counting": self.counting.to_mapping(),
            "phases": [item.to_mapping() for item in self.phases],
        }


def parse_config(value: object) -> RetroConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _fields(value, _CONFIG_FIELDS, "config")
    require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    inputs = _fields(config["inputs"], _INPUT_FIELDS, "inputs")
    counting = _fields(config["counting"], _COUNTING_FIELDS, "counting")
    days = _fields(counting["pull_request_days"], _RANGE_FIELDS, "pull_request_days")
    counts = counting["file_counts"]
    require(
        isinstance(counts, Mapping) and counts,
        "file_counts must be a nonempty object",
    )
    phases = config["phases"]
    require(type(phases) is list, "phases must be a JSON array")
    return RetroConfig(
        name=config["name"],
        statement=config["statement"],
        commit=config["commit"],
        curriculum=Curriculum(
            **_fields(config["curriculum"], _CURRICULUM_FIELDS, "curriculum")
        ),
        inputs=Inputs(
            progress=TableInput(
                **_fields(inputs["progress"], {"path", "header"}, "inputs.progress")
            ),
            daily_map=SectionTableInput(
                **_fields(
                    inputs["daily_map"],
                    {"path", "heading", "header"},
                    "inputs.daily_map",
                )
            ),
            gaps=PhraseInput(
                **_fields(inputs["gaps"], {"path", "phrase"}, "inputs.gaps")
            ),
            workflow=FileInput(
                **_fields(inputs["workflow"], {"path"}, "inputs.workflow")
            ),
            pyproject=FileInput(
                **_fields(inputs["pyproject"], {"path"}, "inputs.pyproject")
            ),
            readiness=FileInput(
                **_fields(inputs["readiness"], {"path"}, "inputs.readiness")
            ),
        ),
        counting=Counting(
            date=counting["date"],
            utc_offset=counting["utc_offset"],
            first_pull_request_day=days["first"],
            last_pull_request_day=days["last"],
            file_counts=tuple(
                FileCount(key, **_fields(item, _FILE_COUNT_FIELDS, f"file count {key}"))
                for key, item in sorted(counts.items())
            ),
        ),
        phases=tuple(Phase(**_fields(item, _PHASE_FIELDS, "phase")) for item in phases),
    )


def read_config(path: Path) -> tuple[bytes, RetroConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise RetroError(str(error)) from error
    try:
        return payload, parse_config(decoded)
    except TypeError as error:
        raise RetroError(f"invalid config: {error}") from error


def load_config(path: Path) -> RetroConfig:
    return read_config(path)[1]
