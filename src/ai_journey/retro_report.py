"""Sealed ledger of the first 90 days, from the git objects of one commit.

``build_report`` reads the pinned commit through ``retro_git`` and runs each
part of the ledger:

* the history: commits per date and per curriculum day, with the totals;
* the days: the PROGRESS row and the Daily map row of each day, the counts
  of each row kind and the counts again for each declared phase;
* the pull requests: the merges that name Days 71 to 89, and the date when
  the work of each day reached the main history;
* the head: the files, CI jobs, console scripts and readiness entries of
  the pinned tree;
* the gaps: the README sentences that name the work that is still open.

The report embeds its config, so a verifier can rebuild it from the report
and the repository alone. The config file is the only file of the working
tree that the ledger reads, and it gives the rules, not the facts. Two
builds of the same config give the same bytes: the report holds no host
name, path, clock or time of the build. It holds no author name and no
e-mail address. ``seal_report`` adds a SHA-256 over the canonical JSON of
the other fields. The seal detects drift. It is not a signature.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from .kernel_launch_io import canonical_sha256
from .retro_config import RetroConfig, RetroError, load_config, require
from .retro_counts import head_mapping
from .retro_gaps import gap_mapping
from .retro_git import PinnedRepository, open_repository
from .retro_history import commit_date, history_mapping
from .retro_pulls import pull_request_mapping
from .retro_rows import (
    daily_map_rows,
    day_mappings,
    phase_mappings,
    progress_rows,
    rows_mapping,
)

SCHEMA_VERSION = 1
REPORT_KIND = "ninety_day_retrospective_ledger"
DIGEST_FIELD = "report_sha256"
REPORT_FIELDS = (
    "schema_version",
    "kind",
    "config",
    "config_sha256",
    "commit",
    "rules",
    "history",
    "days",
    "rows",
    "phases",
    "pull_requests",
    "head",
    "gaps",
    "summary",
    "evidence_boundary",
)
RULES = {
    "source": (
        "Every fact comes from the git objects of the pinned commit: the commits "
        "that it reaches, its tree and the blobs of its input files. The config "
        "file gives the rules. No other file of the working tree, no network call "
        "and no clock takes part."
    ),
    "dates": (
        "A commit date is the author time of the commit in the fixed UTC offset "
        "of the config. Day N falls on the start date plus N minus 1 days, so "
        "Day 0 is the day before the start."
    ),
    "history": (
        "A merge commit has two or more parents. A pull request merge is a merge "
        "commit with the subject 'Merge pull request #N from OWNER/BRANCH'. The "
        "dates run from Day 0 or the first commit to the last day or the last "
        "commit. A date with no commit stays in the list with zeros."
    ),
    "rows": (
        "A day has a PROGRESS row when the PROGRESS table has a row whose first "
        "cell is the day number. A day has a Daily map row when the table of the "
        "README section Daily map has one. A row states what the repository says "
        "about a day. It does not prove the work."
    ),
    "pull_requests": (
        "branch_prs lists the merges whose branch names the day with day-N or "
        "days-N-M. inferred_prs lists the merges whose commit subjects alone name "
        "the day with the words Day N. That list is inference. reached_main_on "
        "is the date of the first-parent commit that brings the merge to the "
        "pinned history. days_behind counts the days from the date of the day "
        "to that date."
    ),
    "head": (
        "The head counts read the pinned tree: the blobs directly in each "
        "counted directory, the job keys of the workflow, the names in "
        "[project.scripts] and the length of each readiness list."
    ),
    "gaps": (
        "A gap is a README sentence that starts with the gap phrase. It is quoted "
        "word for word under the title of its section."
    ),
}
_STATEMENT = (
    "The ledger reads its config file and the git objects of one pinned commit. "
    "Every fact comes from those git objects, and the config gives only the "
    "rules. No other file of the working tree, network call, clock or CI result "
    "took part. The ledger holds no author name and no e-mail address. Its rows "
    "and quotes state what the repository says. They do not show what a person "
    "watched, learned or felt. They do not measure a model, a GPU or a server."
)
EVIDENCE_BOUNDARY: Mapping[str, object] = {
    "facts_from_git_objects_only": True,
    "working_tree_read_besides_config": False,
    "network_used": False,
    "ci_results_used": False,
    "github_merge_times_used": False,
    "author_names_recorded": False,
    "email_addresses_recorded": False,
    "personal_reflection": False,
    "statement": _STATEMENT,
}


def rule_mapping() -> dict[str, str]:
    """Return the stated rules that every part of a report follows."""

    return dict(RULES)


def commit_mapping(
    config: RetroConfig, repository: PinnedRepository, records: Sequence
) -> dict[str, object]:
    """Describe the pinned commit: its tree, parents, date and input blobs."""

    pinned = records[0]
    require(pinned.sha == config.commit, "the history must start at the pinned commit")
    when = commit_date(pinned.author_time, config.counting.zone)
    blobs = repository.blob_ids()
    paths = config.inputs.paths()
    missing = [path for path in paths if path not in blobs]
    require(not missing, f"the pinned tree lacks the input files {missing}")
    return {
        "sha": pinned.sha,
        "tree": repository.tree(),
        "parents": list(pinned.parents),
        "date": when.isoformat(),
        "day": config.curriculum.day_of(when),
        "input_blobs": {path: blobs[path] for path in paths},
    }


def summarize(
    history: Mapping, rows: Mapping, pulls: Mapping, gaps: Mapping
) -> dict[str, object]:
    """Collect the totals that the retrospective guide quotes."""

    days = pulls["days"]
    late = [item for item in days if (item["days_behind"] or 0) > 0]
    most = max((item["days_behind"] for item in late), default=0)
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
        "pull_request_days": len(days),
        "pull_request_days_with_branch_pr": sum(
            bool(item["branch_prs"]) for item in days
        ),
        "pull_request_days_reached_main_late": len(late),
        "most_days_behind": most,
        "most_days_behind_days": [
            item["day"] for item in late if item["days_behind"] == most
        ],
        "open_gap_sentences": gaps["sentences"],
        "open_gap_sections": len(gaps["sections"]),
    }


def build_report(
    config: RetroConfig, repository: PinnedRepository
) -> dict[str, object]:
    """Read the pinned commit and tabulate every part of the ledger."""

    if type(config) is not RetroConfig:
        raise TypeError("config must be RetroConfig")
    require(
        isinstance(repository, PinnedRepository) and repository.commit == config.commit,
        "the repository must pin the commit of the config",
    )
    records = repository.records()
    commit = commit_mapping(config, repository, records)
    inputs = config.inputs
    history = history_mapping(config, records)
    days = day_mappings(
        config,
        progress_rows(repository.text(inputs.progress.path), inputs.progress),
        daily_map_rows(repository.text(inputs.daily_map.path), inputs.daily_map),
        {item["date"]: item["commits"] for item in history["dates"]},
    )
    rows = rows_mapping(days)
    pulls = pull_request_mapping(config, records)
    gaps = gap_mapping(repository.text(inputs.gaps.path), inputs.gaps)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "config": config.to_mapping(),
        "config_sha256": canonical_sha256(config.to_mapping()),
        "commit": commit,
        "rules": rule_mapping(),
        "history": history,
        "days": days,
        "rows": rows,
        "phases": phase_mappings(config, days),
        "pull_requests": pulls,
        "head": head_mapping(config, repository),
        "gaps": gaps,
        "summary": summarize(history, rows, pulls, gaps),
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
    }


def build_from_file(path: Path) -> tuple[RetroConfig, dict[str, object]]:
    """Load a config, open the repository that holds it and build the report."""

    config = load_config(path)
    repository = open_repository(Path(path).parent, config.commit)
    return config, build_report(config, repository)


def report_digest(report: Mapping[str, object]) -> str:
    """Return the SHA-256 of the canonical report without its digest field."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    return canonical_sha256(
        {key: value for key, value in report.items() if key != DIGEST_FIELD}
    )


def seal_report(report: Mapping[str, object]) -> dict[str, object]:
    """Return a copy of an unsealed report with its SHA-256 digest added."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    if DIGEST_FIELD in report:
        raise RetroError("report is already sealed")
    return {**report, DIGEST_FIELD: report_digest(report)}
