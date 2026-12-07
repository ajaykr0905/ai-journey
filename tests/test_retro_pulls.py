"""Tests of the Day 71 to 89 pull request map, from merge subjects and parents."""

import copy
from pathlib import Path

import pytest
from test_retro_git import RepoBuilder

from ai_journey.retro_config import RetroError, load_config, parse_config
from ai_journey.retro_git import CommitRecord, open_repository
from ai_journey.retro_pulls import (
    ancestors,
    branch_days,
    first_parent_chain,
    introductions,
    pull_request_mapping,
    subject_days,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-retrospective.json"
CONFIG = load_config(PATH)


def pinned_to(commit):
    raw = copy.deepcopy(CONFIG.to_mapping())
    raw["commit"] = commit
    return parse_config(raw)


@pytest.fixture
def stacked(tmp_path):
    """A main history with one plain pull request and a stack of three.

    Pull request #104 merges into the branch of #102, #102 merges into the
    branch of #101, and #105 brings that branch to main again. The pinned
    history shows the same shape on 2026-11-18.
    """

    builder = RepoBuilder(tmp_path / "repo")
    builder.commit(
        "Initial commit", {"README.md": "# Stack\n"}, when="2026-11-13T09:00:00+05:30"
    )
    builder.branch("telemetry")
    builder.commit(
        "Add the Day 73 telemetry",
        {"telemetry.txt": "t\n"},
        when="2026-11-16T07:50:00+05:30",
    )
    builder.checkout("main")
    builder.merge(
        "telemetry",
        "Merge pull request #101 from owner/engineering/2026-11-16-day-73-telemetry",
        when="2026-11-18T00:50:45+05:30",
    )
    builder.branch("kernels", "telemetry")
    builder.commit(
        "Add the Day 73 kernels",
        {"kernels.txt": "k\n"},
        when="2026-11-16T16:37:00+05:30",
    )
    builder.branch("matmul", "kernels")
    builder.commit(
        "Model the Day 74 matmul",
        {"matmul.txt": "m\n"},
        when="2026-11-17T10:00:00+05:30",
    )
    builder.checkout("kernels")
    builder.merge(
        "matmul",
        "Merge pull request #104 from owner/engineering/2026-11-17-day-74-matmul",
        when="2026-11-18T07:55:44+05:30",
    )
    builder.checkout("telemetry")
    builder.merge(
        "kernels",
        "Merge pull request #102 from owner/engineering/2026-11-16-day-73-cuda-kernels",
        when="2026-11-18T07:56:12+05:30",
    )
    builder.checkout("main")
    head = builder.merge(
        "telemetry",
        "Merge pull request #105 from owner/engineering/2026-11-16-day-73-telemetry",
        when="2026-11-18T07:58:36+05:30",
    )
    config = pinned_to(head)
    records = open_repository(builder.path, head).records()
    return config, records, pull_request_mapping(config, records)


@pytest.mark.parametrize(
    ("branch", "days"),
    (
        ("engineering/2026-12-06-day-89-radix-cache", [89]),
        ("engineering/2026-12-04-days-86-87-paged-kv-serving", [86, 87]),
        ("engineering/2026-11-15-issue-fixes", []),
        ("docs/2026-11-18-day-75-progress", [75]),
        ("someday-71", []),
        ("day-710", [710]),
        ("days-87-86", []),
        ("days-1-40", []),
    ),
)
def test_a_branch_names_its_days_with_day_n_or_days_n_m(branch, days):
    assert branch_days(branch) == days


def test_a_subject_names_a_day_with_the_words_day_n():
    assert subject_days(
        ["Reuse the Day 74 ceilings", "Add Day 87 and Day 89 notes", "Fix a Day"]
    ) == [74, 87, 89]
    assert subject_days(["Days 0-11 foundation", "Sunday 7", "Day7", "day 7"]) == []


def test_the_chain_and_the_introductions_follow_first_parents():
    graph = {
        record.sha: record
        for record in (
            CommitRecord("d" * 40, ("c" * 40, "b" * 40), 4, "merge"),
            CommitRecord("c" * 40, ("a" * 40,), 3, "main"),
            CommitRecord("b" * 40, ("a" * 40,), 2, "side"),
            CommitRecord("a" * 40, (), 1, "root"),
        )
    }

    assert first_parent_chain(graph, "d" * 40) == ["d" * 40, "c" * 40, "a" * 40]
    owner = introductions(graph, first_parent_chain(graph, "d" * 40))
    assert owner["b" * 40] == "d" * 40 and owner["c" * 40] == "c" * 40
    assert ancestors(graph, "b" * 40) == {"b" * 40, "a" * 40}


def test_a_stacked_pull_request_reaches_main_through_the_merges_that_bring_it(stacked):
    _, _, mapping = stacked
    merges = {item["number"]: item for item in mapping["merges"]}

    assert sorted(merges) == [101, 102, 104, 105]
    assert merges[104]["first_parent"] is False
    assert merges[104]["through"] == [102, 105]
    assert merges[102]["through"] == [105]
    assert merges[101]["through"] == [] and merges[105]["through"] == []
    assert merges[104]["reached_main_on"] == "2026-11-18"
    assert merges[104]["main_commit"] == merges[105]["sha"]
    assert merges[104]["merged_at"] == "2026-11-18T07:55:44+05:30"
    assert merges[104]["branch"] == "engineering/2026-11-17-day-74-matmul"
    assert merges[104]["non_merge_commits"] == 1
    assert merges[102]["non_merge_commits"] == 2
    assert merges[105]["non_merge_commits"] == 2
    assert merges[101]["non_merge_commits"] == 1
    assert merges[105]["subject_days"] == [73, 74]
    assert merges[104]["first_commit_date"] == "2026-11-17"
    assert merges[105]["first_commit_date"] == "2026-11-16"


def test_the_day_map_keeps_branch_names_apart_from_subject_inference(stacked):
    _, _, mapping = stacked
    days = {item["day"]: item for item in mapping["days"]}

    assert (mapping["first_day"], mapping["last_day"]) == (71, 89)
    assert list(days) == list(range(71, 90))
    assert days[73]["branch_prs"] == [101, 102, 105]
    assert days[73]["inferred_prs"] == []
    assert days[73]["reached_main_on"] == "2026-11-18"
    assert days[73]["days_behind"] == 2
    assert days[74]["branch_prs"] == [104]
    assert days[74]["inferred_prs"] == [102, 105]
    assert days[74]["days_behind"] == 1
    assert days[72] == {
        "day": 72,
        "date": "2026-11-15",
        "branch_prs": [],
        "inferred_prs": [],
        "reached_main_on": None,
        "days_behind": None,
    }


def test_records_without_a_parent_or_the_pinned_commit_are_refused(stacked):
    config, records, _ = stacked

    with pytest.raises(RetroError, match="pinned commit"):
        pull_request_mapping(pinned_to("f" * 40), records)
    with pytest.raises(RetroError, match="lack the parent"):
        pull_request_mapping(config, records[:-1])


@pytest.fixture(scope="module")
def pinned():
    records = open_repository(PATH.parent, CONFIG.commit).records()
    return records, pull_request_mapping(CONFIG, records)


def test_the_pinned_map_of_days_71_to_89(pinned):
    _, mapping = pinned
    days = {item["day"]: item for item in mapping["days"]}

    assert {day: item["branch_prs"] for day, item in days.items()} == {
        71: [85],
        72: [],
        73: [101, 102, 105],
        74: [104],
        75: [106, 107],
        76: [110],
        77: [111],
        78: [112],
        79: [113],
        80: [114],
        81: [115],
        82: [117],
        83: [118],
        84: [119],
        85: [],
        86: [120],
        87: [120],
        88: [121],
        89: [122],
    }
    assert {day: item["days_behind"] for day, item in days.items()} == {
        71: 0, 72: None, 73: 2, 74: 1, 75: 0, 76: 1, 77: 1, 78: 2, 79: 1, 80: 0,
        81: 0, 82: 3, 83: 5, 84: 8, 85: None, 86: 6, 87: 5, 88: 5, 89: 4,
    }  # fmt: skip
    assert days[84]["reached_main_on"] == "2026-12-05"
    assert days[89]["reached_main_on"] == "2026-12-06"
    assert days[71]["inferred_prs"] == [82]


def test_the_pinned_merges_and_the_commits_that_they_bring(pinned):
    records, mapping = pinned
    merges = {item["number"]: item for item in mapping["merges"]}

    assert {number: item["non_merge_commits"] for number, item in merges.items()} == {
        82: 64, 85: 97, 101: 46, 102: 137, 104: 99, 105: 137, 106: 76, 107: 2,
        110: 28, 111: 30, 112: 32, 113: 32, 114: 28, 115: 26, 117: 38, 118: 32,
        119: 35, 120: 59, 121: 32, 122: 30,
    }  # fmt: skip
    assert [number for number, item in merges.items() if not item["first_parent"]] == [
        102,
        104,
    ]
    assert merges[104]["through"] == [102, 105]
    assert merges[102]["through"] == [105]
    assert merges[82]["branch_days"] == [70]
    assert merges[82]["subject_days"] == [71, 74]
    assert (merges[119]["first_commit_date"], merges[119]["last_commit_date"]) == (
        "2026-11-28",
        "2026-12-05",
    )
    assert merges[122]["merged_at"] == "2026-12-06T21:35:18+05:30"
    assert merges[122]["sha"] == CONFIG.commit
    subjects = {record.sha: record.subject for record in records}
    for number, item in merges.items():
        subject = subjects[item["sha"]]
        assert subject.startswith(f"Merge pull request #{number} from ")
        assert subject.endswith("/" + item["branch"])
        assert item["branch_days"] == branch_days(item["branch"])
