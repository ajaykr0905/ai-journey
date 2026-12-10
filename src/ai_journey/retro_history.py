"""Count the pinned history per date and per curriculum day.

A commit's date is its author time in the UTC offset of the config, which
is +05:30 for this repository. ``history_mapping`` lists every date from
Day 0 or the first commit, whichever is earlier, to the last day or the
last commit, whichever is later. Each date carries its curriculum day and
its counts of commits and merge commits. A date with no commit stays in the
list with zeros.

The totals count the non-merge commits, the merge commits, and the merge
commits whose subject is ``Merge pull request #N from OWNER/BRANCH``. They
also split the commits into those before Day 1, those on the dates of Day 1
to the last day, and those after the last day. A commit date says when the
author made the commit. It does not say when the work of a day happened.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone

from .retro_config import RetroConfig, require
from .retro_git import CommitRecord

PULL_REQUEST_SUBJECT = re.compile(
    r"Merge pull request #([1-9][0-9]{0,6}) from "
    r"([A-Za-z0-9][A-Za-z0-9-]{0,38})/(\S{1,200})"
)


def pull_request_subject(subject: str) -> tuple[int, str] | None:
    """Return the number and the branch of a pull request merge subject.

    The branch is the part after ``OWNER/``, so no account name is kept.
    """

    match = PULL_REQUEST_SUBJECT.fullmatch(subject)
    if match is None:
        return None
    return int(match.group(1)), match.group(3)


def commit_date(author_time: int, zone: timezone) -> date:
    """Return the date of an author time in one fixed UTC offset."""

    return datetime.fromtimestamp(author_time, zone).date()


def commit_dates(
    config: RetroConfig, records: Sequence[CommitRecord]
) -> dict[str, date]:
    """Map each commit SHA to its date in the configured offset."""

    zone = config.counting.zone
    return {record.sha: commit_date(record.author_time, zone) for record in records}


def _point(config: RetroConfig, record: CommitRecord, when: date) -> dict[str, object]:
    return {
        "sha": record.sha,
        "date": when.isoformat(),
        "day": config.curriculum.day_of(when),
    }


def history_mapping(
    config: RetroConfig, records: Sequence[CommitRecord]
) -> dict[str, object]:
    """Count the commits of the pinned history per date, with the totals."""

    require(
        type(config) is RetroConfig and records,
        "history needs the config and at least one commit",
    )
    require(
        records[0].sha == config.commit,
        "the history must start at the pinned commit",
    )
    curriculum = config.curriculum
    dates = commit_dates(config, records)
    commits = Counter(dates.values())
    merges = Counter(dates[record.sha] for record in records if record.merge)
    first = min(records, key=lambda record: (record.author_time, record.sha))
    last = max(records, key=lambda record: (record.author_time, record.sha))
    start = min(curriculum.date_of(0), dates[first.sha])
    end = max(curriculum.date_of(curriculum.days), dates[last.sha])
    listing = []
    when = start
    while when <= end:
        listing.append(
            {
                "date": when.isoformat(),
                "day": curriculum.day_of(when),
                "commits": commits[when],
                "merge_commits": merges[when],
            }
        )
        when += timedelta(days=1)
    days = [curriculum.day_of(value) for value in dates.values()]
    return {
        "commits": len(records),
        "non_merge_commits": sum(not record.merge for record in records),
        "merge_commits": sum(record.merge for record in records),
        "pull_request_merges": sum(
            record.merge and pull_request_subject(record.subject) is not None
            for record in records
        ),
        "root_commits": sum(not record.parents for record in records),
        "first_commit": _point(config, first, dates[first.sha]),
        "last_commit": _point(config, last, dates[last.sha]),
        "dates": listing,
        "dates_with_commits": sum(item["commits"] > 0 for item in listing),
        "days_without_commits": [
            day
            for day in range(1, curriculum.days + 1)
            if commits[curriculum.date_of(day)] == 0
        ],
        "commits_before_curriculum": sum(day < 1 for day in days),
        "commits_in_curriculum": sum(1 <= day <= curriculum.days for day in days),
        "commits_after_curriculum": sum(day > curriculum.days for day in days),
    }
