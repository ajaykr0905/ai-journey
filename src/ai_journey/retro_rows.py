"""Find the PROGRESS row and the Daily map row of each curriculum day.

Both tables come from files of the pinned commit. ``progress_rows`` reads
the PROGRESS table under its exact header line. ``daily_map_rows`` reads the
table under its exact header in the README section that starts at the
heading ``## Daily map`` and ends at the next level-2 heading. A row is a
table line whose first cell is a day number. A table must not repeat a day
or name a day outside Day 0 to the last day.

``day_mappings`` lists Day 0 to the last day. Each day names its date, the
commits on that date and the rows that it has: ``both``, ``progress``,
``daily_map`` or ``neither``. It keeps the Daily map date and focus and the
PROGRESS code status as the files state them. ``rows_mapping`` counts the
kinds, and ``phase_mappings`` counts them again for each declared phase. A
row states what the repository says about a day. It does not prove the
work.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from .retro_config import (
    RetroConfig,
    SectionTableInput,
    TableInput,
    require,
    table_cells,
)

ROW_KINDS = ("both", "progress", "daily_map", "neither")
FENCE = "```"
_DAY = re.compile(r"0|[1-9][0-9]{0,2}")
_SEPARATOR = re.compile(r"\|(?:\s*:?-+:?\s*\|)+")


def markdown_sections(text: str) -> list[tuple[str, list[str]]]:
    """Split Markdown into level-2 sections; a fenced block never starts one.

    Each section is its heading line and the lines below it. The lines
    before the first heading form a section whose heading is empty. A line
    that starts with three backticks opens or closes a fenced block.
    """

    sections: list[tuple[str, list[str]]] = [("", [])]
    fenced = False
    for line in text.split("\n"):
        if line.startswith(FENCE):
            fenced = not fenced
        elif not fenced and line.startswith("## "):
            sections.append((line, []))
            continue
        sections[-1][1].append(line)
    return sections


def table_rows(text: str, header: str, label: str) -> dict[int, tuple[str, ...]]:
    """Return the rows under one exact header line, keyed by their day number."""

    lines = text.split("\n")
    found = [index for index, line in enumerate(lines) if line.rstrip() == header]
    require(len(found) == 1, f"{label} must hold the header line {header!r} once")
    width = len(table_cells(header))
    start = found[0] + 1
    require(
        start < len(lines) and _SEPARATOR.fullmatch(lines[start].strip()) is not None,
        f"{label}: the line after the header must be a table separator",
    )
    rows: dict[int, tuple[str, ...]] = {}
    for line in lines[start + 1 :]:
        if not line.startswith("|"):
            break
        cells = table_cells(line)
        require(
            len(cells) == width,
            f"{label}: a row has {len(cells)} cells, not {width}",
        )
        require(
            _DAY.fullmatch(cells[0]) is not None,
            f"{label}: the first cell of a row is not a day number: {cells[0]!r}",
        )
        day = int(cells[0])
        require(day not in rows, f"{label} repeats Day {day}")
        rows[day] = cells[1:]
    return rows


def progress_rows(text: str, source: TableInput) -> dict[int, tuple[str, ...]]:
    """Return the PROGRESS rows: the code status first, then the other cells."""

    require(type(source) is TableInput, "source must be TableInput")
    return table_rows(text, source.header, source.path)


def daily_map_rows(text: str, source: SectionTableInput) -> dict[int, tuple[str, ...]]:
    """Return the Daily map rows of the README: the date, then the focus."""

    require(type(source) is SectionTableInput, "source must be SectionTableInput")
    found = [
        lines for heading, lines in markdown_sections(text) if heading == source.heading
    ]
    require(
        len(found) == 1,
        f"{source.path} must hold the heading {source.heading!r} once",
    )
    return table_rows(
        "\n".join(found[0]), source.header, f"{source.path} {source.heading}"
    )


def _kind(progress: bool, daily_map: bool) -> str:
    if progress and daily_map:
        return "both"
    if progress:
        return "progress"
    return "daily_map" if daily_map else "neither"


def day_mappings(
    config: RetroConfig,
    progress: Mapping[int, Sequence[str]],
    daily_map: Mapping[int, Sequence[str]],
    commits_by_date: Mapping[str, int],
) -> list[dict[str, object]]:
    """List Day 0 to the last day with its date, its commits and its rows."""

    require(type(config) is RetroConfig, "config must be RetroConfig")
    last = config.curriculum.days
    for label, rows in (("PROGRESS", progress), ("Daily map", daily_map)):
        outside = sorted(day for day in rows if not 0 <= day <= last)
        require(
            not outside, f"the {label} table names days outside 0 to {last}: {outside}"
        )
    days = []
    for day in range(0, last + 1):
        when = config.curriculum.date_of(day).isoformat()
        status = progress.get(day)
        mapped = daily_map.get(day)
        days.append(
            {
                "day": day,
                "date": when,
                "commits": commits_by_date.get(when, 0),
                "rows": _kind(status is not None, mapped is not None),
                "daily_map_date": None if mapped is None else mapped[0],
                "daily_map_focus": None if mapped is None else mapped[1],
                "progress_status": None if status is None else status[0],
            }
        )
    return days


def _days(days: Sequence[Mapping], kind: str) -> list[int]:
    return [item["day"] for item in days if item["rows"] == kind]


def rows_mapping(days: Sequence[Mapping]) -> dict[str, object]:
    """Count the days of each row kind, and check the Daily map dates."""

    progress = sorted(_days(days, "both") + _days(days, "progress"))
    daily_map = sorted(_days(days, "both") + _days(days, "daily_map"))
    return {
        "days": len(days),
        "progress_rows": len(progress),
        "daily_map_rows": len(daily_map),
        "both": _days(days, "both"),
        "progress_only": _days(days, "progress"),
        "daily_map_only": _days(days, "daily_map"),
        "neither": _days(days, "neither"),
        "days_without_progress_row": len(days) - len(progress),
        "days_without_daily_map_row": len(days) - len(daily_map),
        "progress_last_day": max(progress, default=None),
        "daily_map_last_day": max(daily_map, default=None),
        "daily_map_dates_off_rule": [
            item["day"]
            for item in days
            if item["daily_map_date"] is not None
            and item["daily_map_date"] != item["date"]
        ],
    }


def phase_mappings(
    config: RetroConfig, days: Sequence[Mapping]
) -> list[dict[str, object]]:
    """Count the row kinds and the commits of each declared phase."""

    phases = []
    for phase in config.phases:
        part = [
            item for item in days if phase.first_day <= item["day"] <= phase.last_day
        ]
        require(
            len(part) == phase.last_day - phase.first_day + 1,
            f"phase {phase.key} lacks some of its days",
        )
        phases.append(
            {
                "key": phase.key,
                "title": phase.title,
                "first_day": phase.first_day,
                "last_day": phase.last_day,
                "first_date": part[0]["date"],
                "last_date": part[-1]["date"],
                "days": len(part),
                "both": len(_days(part, "both")),
                "progress_only": len(_days(part, "progress")),
                "daily_map_only": len(_days(part, "daily_map")),
                "neither": len(_days(part, "neither")),
                "neither_days": _days(part, "neither"),
                "commits": sum(item["commits"] for item in part),
            }
        )
    return phases
