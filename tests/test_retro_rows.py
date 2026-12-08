"""Tests of the PROGRESS and Daily map rows of each Day 90 curriculum day."""

import copy
from pathlib import Path

import pytest

from ai_journey.retro_config import (
    RetroError,
    SectionTableInput,
    TableInput,
    load_config,
    parse_config,
)
from ai_journey.retro_git import open_repository
from ai_journey.retro_history import history_mapping
from ai_journey.retro_rows import (
    daily_map_rows,
    day_mappings,
    markdown_sections,
    phase_mappings,
    progress_rows,
    rows_mapping,
    table_rows,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-retrospective.json"
CONFIG = load_config(PATH)
PROGRESS = TableInput("PROGRESS.md", "| Day | Code status | Lecture status |")
DAILY = SectionTableInput("README.md", "## Daily map", "| Day | Date | Focus |")
README = """# Title

```bash
## Daily map
| Day | Date | Focus |
```

## Daily map

Intro text.

| Day | Date | Focus |
|---:|:---:|---|
| 0 | 2026-09-04 | Setup |
| 2 | 2026-09-07 | A date off the rule |

## License
| Day | Date | Focus |
"""


def small_config(days=3):
    raw = copy.deepcopy(CONFIG.to_mapping())
    raw["curriculum"]["days"] = days
    raw["counting"]["pull_request_days"] = {"first": 1, "last": days}
    raw["phases"] = [
        {"key": "first", "first_day": 0, "last_day": 1, "title": "First"},
        {"key": "rest", "first_day": 2, "last_day": days, "title": "Rest"},
    ]
    return parse_config(raw)


@pytest.fixture(scope="module")
def pinned():
    repository = open_repository(PATH.parent, CONFIG.commit)
    history = history_mapping(CONFIG, repository.records())
    days = day_mappings(
        CONFIG,
        progress_rows(repository.text("PROGRESS.md"), CONFIG.inputs.progress),
        daily_map_rows(repository.text("README.md"), CONFIG.inputs.daily_map),
        {item["date"]: item["commits"] for item in history["dates"]},
    )
    return days, rows_mapping(days), phase_mappings(CONFIG, days)


def test_a_fenced_block_never_starts_a_section():
    sections = markdown_sections(README)

    assert [heading for heading, _ in sections] == ["", "## Daily map", "## License"]
    assert "## Daily map" in sections[0][1]


def test_the_daily_map_table_comes_from_its_own_section():
    rows = daily_map_rows(README, DAILY)

    assert rows == {
        0: ("2026-09-04", "Setup"),
        2: ("2026-09-07", "A date off the rule"),
    }


def test_the_days_keep_their_rows_and_the_dates_that_break_the_rule():
    config = small_config()
    progress = {0: ("Set up", "x"), 1: ("Notes", "y"), 3: ("Code", "z")}
    days = day_mappings(
        config,
        progress,
        daily_map_rows(README, DAILY),
        {"2026-09-04": 2, "2026-09-06": 5},
    )

    assert [item["rows"] for item in days] == [
        "both",
        "progress",
        "daily_map",
        "progress",
    ]
    assert [item["commits"] for item in days] == [2, 0, 5, 0]
    assert days[2] == {
        "day": 2,
        "date": "2026-09-06",
        "commits": 5,
        "rows": "daily_map",
        "daily_map_date": "2026-09-07",
        "daily_map_focus": "A date off the rule",
        "progress_status": None,
    }
    rows = rows_mapping(days)
    assert rows["both"] == [0] and rows["progress_only"] == [1, 3]
    assert rows["daily_map_only"] == [2] and rows["neither"] == []
    assert rows["daily_map_dates_off_rule"] == [2]
    assert (rows["progress_last_day"], rows["daily_map_last_day"]) == (3, 2)
    phases = phase_mappings(config, days)
    assert [(item["key"], item["days"], item["commits"]) for item in phases] == [
        ("first", 2, 2),
        ("rest", 2, 5),
    ]
    assert phases[1]["first_date"] == "2026-09-06"
    assert phases[1]["progress_only"] == 1 and phases[1]["daily_map_only"] == 1


BROKEN = (
    ("| Day | Code status | Lecture status |\n| 1 | a | b |\n", "separator"),
    ("no table\n", "once"),
    (
        "| Day | Code status | Lecture status |\n|---|---|---|\n"
        "| Day | Code status | Lecture status |\n",
        "once",
    ),
    ("| Day | Code status | Lecture status |\n|---|---|---|\n| 1 | a |\n", "2 cells"),
    (
        "| Day | Code status | Lecture status |\n|---|---|---|\n| one | a | b |\n",
        "day number",
    ),
    (
        "| Day | Code status | Lecture status |\n|---|---|---|\n| 01 | a | b |\n",
        "day number",
    ),
    (
        "| Day | Code status | Lecture status |\n|---|---|---|\n| 1 | a | b |\n| 1 | c | d |\n",
        "repeats Day 1",
    ),
)


@pytest.mark.parametrize(("text", "message"), BROKEN)
def test_a_broken_table_is_refused(text, message):
    with pytest.raises(RetroError, match=message):
        progress_rows(text, PROGRESS)


def test_a_table_ends_at_its_first_line_that_is_not_a_row():
    text = (
        "| Day | Code status | Lecture status |\n|---|---|---|\n| 1 | a | b |\n\n"
        "| 2 | after | the gap |\n"
    )

    assert table_rows(text, PROGRESS.header, "PROGRESS.md") == {1: ("a", "b")}


def test_rows_outside_the_plan_and_a_missing_heading_are_refused():
    with pytest.raises(RetroError, match="outside 0 to 3"):
        day_mappings(small_config(), {4: ("late",)}, {}, {})
    with pytest.raises(RetroError, match="heading '## Daily map' once"):
        daily_map_rows("# Only a title\n", DAILY)


def test_the_pinned_rows_of_each_kind(pinned):
    days, rows, _ = pinned

    assert rows["days"] == 91
    assert rows["progress_rows"] == 62 and rows["daily_map_rows"] == 51
    assert len(rows["both"]) == 41
    assert rows["progress_only"] == [
        38,
        40,
        41,
        44,
        59,
        65,
        66,
        *range(75, 85),
        86,
        87,
        88,
        89,
    ]
    assert rows["daily_map_only"] == [48, 49, 50, 51, 55, 57, 63, 68, 69, 70]
    assert rows["neither"] == [
        29, 30, 39, 46, 47, 52, 53, 54, 56, 58, 61, 64, 67, 71, 72, 73, 74, 85, 90,
    ]  # fmt: skip
    assert rows["days_without_progress_row"] == 29
    assert rows["days_without_daily_map_row"] == 40
    assert rows["progress_last_day"] == 89 and rows["daily_map_last_day"] == 70
    assert rows["daily_map_dates_off_rule"] == []
    assert days[3]["daily_map_focus"].startswith("Gradient descent for")
    assert days[89]["progress_status"].startswith(
        "An exact radix tree prefix cache simulator beside the Day 87 block cache"
    )
    assert days[90] == {
        "day": 90,
        "date": "2026-12-03",
        "commits": 0,
        "rows": "neither",
        "daily_map_date": None,
        "daily_map_focus": None,
        "progress_status": None,
    }


def test_the_pinned_phases_split_the_days_and_the_commits(pinned):
    days, rows, phases = pinned

    assert [item["key"] for item in phases] == [phase.key for phase in CONFIG.phases]
    assert [item["neither_days"] for item in phases] == [
        [],
        [29, 30],
        [39, 46, 47],
        [52, 53, 54, 56, 58, 61, 64, 67],
        [71, 72, 73, 74, 85, 90],
    ]
    assert [item["commits"] for item in phases] == [7, 432, 288, 851, 711]
    assert sum(item["commits"] for item in phases) == 2289
    assert sum(item["days"] for item in phases) == rows["days"]
    for kind, key in (("both", "both"), ("progress_only", "progress_only")):
        assert sum(item[kind] for item in phases) == len(rows[key])
