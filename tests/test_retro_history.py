"""Tests of the Day 90 commit counts per date and per curriculum day."""

import copy
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from ai_journey.retro_config import RetroError, load_config, parse_config
from ai_journey.retro_git import CommitRecord, open_repository
from ai_journey.retro_history import (
    commit_date,
    commit_dates,
    history_mapping,
    pull_request_subject,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-retrospective.json"
CONFIG = load_config(PATH)
IST = timezone(timedelta(hours=5, minutes=30))


def stamp(text):
    return int(datetime.fromisoformat(text).timestamp())


def record(sha, parents, when, subject="Add a lab"):
    return CommitRecord(
        sha * 40, tuple(item * 40 for item in parents), stamp(when), subject
    )


def small_config(start="2026-09-05", days=3):
    """Return the pinned config with a short plan, one phase and commit c...c."""

    raw = copy.deepcopy(CONFIG.to_mapping())
    raw["commit"] = "c" * 40
    raw["curriculum"] = {"start": start, "days": days}
    raw["counting"]["pull_request_days"] = {"first": 1, "last": days}
    raw["phases"] = [
        {"key": "all", "first_day": 0, "last_day": days, "title": "All days"}
    ]
    return parse_config(raw)


@pytest.fixture(scope="module")
def pinned():
    repository = open_repository(PATH.parent, CONFIG.commit)
    return history_mapping(CONFIG, repository.records())


@pytest.mark.parametrize(
    ("subject", "parsed"),
    (
        (
            "Merge pull request #122 from owner/engineering/2026-12-06-day-89-radix-cache",
            (122, "engineering/2026-12-06-day-89-radix-cache"),
        ),
        ("Merge pull request #74 from owner/owner-patch-1", (74, "owner-patch-1")),
        ("Build tamper-evident serving experiment evidence (#70)", None),
        ("Merge branch 'main' into engineering/day-73", None),
        ("Merge pull request #0 from owner/x", None),
        ("Merge pull request #12 from owner", None),
        ("Merge pull request #12 from owner/x y", None),
    ),
)
def test_only_the_github_merge_subject_names_a_pull_request(subject, parsed):
    assert pull_request_subject(subject) == parsed


def test_a_commit_date_is_the_author_time_in_the_configured_offset():
    late_utc = int(datetime(2026, 9, 14, 23, 0, tzinfo=timezone.utc).timestamp())

    # 23:00 UTC on 14 September is 04:30 on 15 September in +05:30.
    assert commit_date(late_utc, CONFIG.counting.zone) == date(2026, 9, 15)
    assert commit_date(late_utc, timezone.utc) == date(2026, 9, 14)
    records = [CommitRecord("a" * 40, (), late_utc, "x")]
    assert commit_dates(CONFIG, records) == {"a" * 40: date(2026, 9, 15)}


def test_the_dates_cover_day_0_to_the_last_commit_with_zero_days_kept():
    config = small_config(start="2026-09-05", days=3)
    records = [
        record(
            "c",
            ("b", "a"),
            "2026-09-09T10:00:00+05:30",
            "Merge pull request #2 from o/day-2",
        ),
        record("b", ("a",), "2026-09-06T23:59:59+05:30"),
        record("a", (), "2026-09-06T00:00:00+05:30", "Initial commit"),
    ]
    history = history_mapping(config, records)

    assert [item["date"] for item in history["dates"]] == [
        "2026-09-04",
        "2026-09-05",
        "2026-09-06",
        "2026-09-07",
        "2026-09-08",
        "2026-09-09",
    ]
    assert [item["day"] for item in history["dates"]] == [0, 1, 2, 3, 4, 5]
    assert [item["commits"] for item in history["dates"]] == [0, 0, 2, 0, 0, 1]
    assert [item["merge_commits"] for item in history["dates"]] == [0, 0, 0, 0, 0, 1]
    assert history["commits"] == 3 and history["non_merge_commits"] == 2
    assert history["merge_commits"] == 1 and history["pull_request_merges"] == 1
    assert history["root_commits"] == 1
    assert history["first_commit"] == {"sha": "a" * 40, "date": "2026-09-06", "day": 2}
    assert history["last_commit"] == {"sha": "c" * 40, "date": "2026-09-09", "day": 5}
    assert history["dates_with_commits"] == 2
    assert history["days_without_commits"] == [1, 3]
    assert history["commits_before_curriculum"] == 0
    assert history["commits_in_curriculum"] == 2
    assert history["commits_after_curriculum"] == 1


def test_commits_before_day_1_extend_the_dates_backward():
    config = small_config(start="2026-09-05", days=2)
    records = [
        record("c", ("a",), "2026-09-06T08:00:00+05:30"),
        record("a", (), "2026-09-01T08:00:00+05:30"),
    ]
    history = history_mapping(config, records)

    assert history["dates"][0] == {
        "date": "2026-09-01",
        "day": -3,
        "commits": 1,
        "merge_commits": 0,
    }
    assert history["dates"][-1]["date"] == "2026-09-06"
    assert history["commits_before_curriculum"] == 1


def test_the_history_must_start_at_the_pinned_commit():
    config = small_config()
    with pytest.raises(RetroError, match="start at the pinned commit"):
        history_mapping(config, [record("a", (), "2026-09-06T08:00:00+05:30")])
    with pytest.raises(RetroError, match="at least one commit"):
        history_mapping(config, [])


def test_the_pinned_history_counts(pinned):
    assert pinned["commits"] == 2388
    assert pinned["non_merge_commits"] == 2214
    assert pinned["merge_commits"] == 174
    assert pinned["pull_request_merges"] == 87
    assert pinned["root_commits"] == 1
    assert pinned["first_commit"]["date"] == "2026-09-15"
    assert pinned["first_commit"]["day"] == 11
    assert pinned["first_commit"]["sha"].startswith("24beb3c9")
    assert pinned["last_commit"] == {
        "sha": CONFIG.commit,
        "date": "2026-12-06",
        "day": 93,
    }
    assert pinned["dates_with_commits"] == 74
    assert len(pinned["dates"]) == 94
    assert pinned["commits_before_curriculum"] == 0
    assert pinned["commits_in_curriculum"] == 2289
    assert pinned["commits_after_curriculum"] == 99
    assert pinned["days_without_commits"] == [
        *range(1, 11),
        18,
        29,
        36,
        39,
        46,
        82,
        87,
        89,
        90,
    ]


def test_the_pinned_dates_match_the_counts_of_the_history_notes(pinned):
    by_date = {item["date"]: item["commits"] for item in pinned["dates"]}

    # The counts per date that a read-only survey of git log gave on 2026-12-07.
    assert by_date["2026-09-15"] == 1 and by_date["2026-09-16"] == 2
    assert by_date["2026-10-26"] == 117 and by_date["2026-10-27"] == 121
    assert by_date["2026-11-13"] == 108 and by_date["2026-11-14"] == 101
    assert by_date["2026-12-04"] == 27 and by_date["2026-12-05"] == 34
    assert by_date["2026-12-06"] == 38
    assert sum(by_date.values()) == pinned["commits"]
    assert json.dumps(pinned).isascii()
