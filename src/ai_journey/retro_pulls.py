"""Map Days 71 to 89 to pull request merges by their subjects and parents.

A pull request merge is a merge commit whose subject is ``Merge pull request
#N from OWNER/BRANCH``. The map states only what the subjects and the parents
of the merges prove:

* a branch names a day with ``day-N``, or a range of days with ``days-N-M``;
* a merge brings the commits that its other parents reach and its first
  parent does not reach. The subjects of the non-merge commits that it
  brings name days with the words ``Day N``. A subject can name a day whose
  work the merge only reuses, so the map keeps these days apart as
  inference;
* a merge that is not on the first-parent chain of the pinned commit lists
  each pull request merge that brings it. The first-parent commit that
  brings a merge gives the date when it reached the main history.

For each day of the range, ``branch_prs`` lists the pull requests whose
branch names the day. ``reached_main_on`` is the date when the first of them
reached the main history, and ``days_behind`` counts the days from the date
of the day to that date. ``inferred_prs`` lists the pull requests whose
commit subjects alone name the day: this list is inference, not proof.
Dates are author dates of the merge commits. GitHub merge times need the
network and are not here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime

from .retro_config import RetroConfig, require
from .retro_git import CommitRecord
from .retro_history import commit_dates, pull_request_subject

MAX_RANGE_DAYS = 31
_BRANCH_DAY = re.compile(r"(?<![a-z0-9])day-([0-9]{1,3})(?![0-9])")
_BRANCH_DAYS = re.compile(r"(?<![a-z0-9])days-([0-9]{1,3})-([0-9]{1,3})(?![0-9])")
_SUBJECT_DAY = re.compile(r"(?<![A-Za-z0-9])Day ([0-9]{1,3})(?![0-9])")


def branch_days(branch: str) -> list[int]:
    """Return the days that a branch name names with day-N or days-N-M."""

    days = {int(match.group(1)) for match in _BRANCH_DAY.finditer(branch)}
    for match in _BRANCH_DAYS.finditer(branch):
        first, last = int(match.group(1)), int(match.group(2))
        if first <= last <= first + MAX_RANGE_DAYS:
            days.update(range(first, last + 1))
    return sorted(days)


def subject_days(subjects: Iterable[str]) -> list[int]:
    """Return the days that any of the subjects names with the words Day N."""

    return sorted(
        {
            int(match.group(1))
            for subject in subjects
            for match in _SUBJECT_DAY.finditer(subject)
        }
    )


def first_parent_chain(graph: Mapping[str, CommitRecord], head: str) -> list[str]:
    """Return the first-parent chain from ``head`` to a root, newest first."""

    chain = [head]
    while graph[chain[-1]].parents:
        chain.append(graph[chain[-1]].parents[0])
    return chain


def ancestors(graph: Mapping[str, CommitRecord], start: str) -> frozenset[str]:
    """Return ``start`` and every commit that it reaches."""

    seen: set[str] = set()
    stack = [start]
    while stack:
        sha = stack.pop()
        if sha in seen:
            continue
        seen.add(sha)
        stack.extend(graph[sha].parents)
    return frozenset(seen)


def introductions(
    graph: Mapping[str, CommitRecord], chain: Sequence[str]
) -> dict[str, str]:
    """Map each commit to the oldest first-parent commit that reaches it."""

    owner: dict[str, str] = {}
    for link in reversed(chain):
        stack = [link]
        while stack:
            sha = stack.pop()
            if sha in owner:
                continue
            owner[sha] = link
            stack.extend(graph[sha].parents)
    return owner


def pull_request_mapping(
    config: RetroConfig, records: Sequence[CommitRecord]
) -> dict[str, object]:
    """List the pull request merges that name a day of the range, and the day map."""

    require(type(config) is RetroConfig, "config must be RetroConfig")
    graph = {record.sha: record for record in records}
    require(config.commit in graph, "the records must hold the pinned commit")
    missing = sorted(
        {parent for record in records for parent in record.parents} - set(graph)
    )
    require(not missing, f"the records lack the parent {missing[:1]}")
    dates = commit_dates(config, records)
    zone = config.counting.zone
    chain = first_parent_chain(graph, config.commit)
    on_chain = set(chain)
    owner = introductions(graph, chain)
    merges = [
        (record, parsed)
        for record in records
        if record.merge and (parsed := pull_request_subject(record.subject))
    ]
    reach: dict[str, frozenset[str]] = {}

    def reached(sha: str) -> frozenset[str]:
        if sha not in reach:
            reach[sha] = ancestors(graph, sha)
        return reach[sha]

    brought = {
        record.sha: reached(record.sha) - reached(record.parents[0])
        for record, _ in merges
    }
    first = config.counting.first_pull_request_day
    last = config.counting.last_pull_request_day
    entries = []
    for record, (number, branch) in merges:
        commits = [graph[sha] for sha in brought[record.sha] if not graph[sha].merge]
        named = branch_days(branch)
        mentioned = subject_days(item.subject for item in commits)
        if not any(first <= day <= last for day in named + mentioned):
            continue
        holders = sorted(
            (other.author_time, other_number)
            for other, (other_number, _) in merges
            if other.sha != record.sha and record.sha in brought[other.sha]
        )
        on = sorted(dates[item.sha] for item in commits)
        entries.append(
            {
                "number": number,
                "branch": branch,
                "sha": record.sha,
                "merged_at": datetime.fromtimestamp(
                    record.author_time, zone
                ).isoformat(),
                "first_parent": record.sha in on_chain,
                "through": [item for _, item in holders],
                "main_commit": owner[record.sha],
                "reached_main_on": dates[owner[record.sha]].isoformat(),
                "non_merge_commits": len(commits),
                "first_commit_date": on[0].isoformat() if on else None,
                "last_commit_date": on[-1].isoformat() if on else None,
                "branch_days": named,
                "subject_days": mentioned,
            }
        )
    entries.sort(key=lambda item: item["number"])
    numbers = [item["number"] for item in entries]
    require(len(set(numbers)) == len(numbers), "two merges name the same pull request")
    days = []
    for day in range(first, last + 1):
        when = config.curriculum.date_of(day)
        named = [item for item in entries if day in item["branch_days"]]
        main = min((item["reached_main_on"] for item in named), default=None)
        days.append(
            {
                "day": day,
                "date": when.isoformat(),
                "branch_prs": [item["number"] for item in named],
                "inferred_prs": [
                    item["number"]
                    for item in entries
                    if day in item["subject_days"] and day not in item["branch_days"]
                ],
                "reached_main_on": main,
                "days_behind": (
                    None if main is None else (date.fromisoformat(main) - when).days
                ),
            }
        )
    return {"first_day": first, "last_day": last, "merges": entries, "days": days}
