"""Tests of the independent verifier of sealed Day 90 ledgers."""

import copy
import json
import os
import subprocess
from pathlib import Path

import pytest
from test_retro_git import RepoBuilder, partial_clone
from test_retro_report import small_ledger

from ai_journey import retro_verify
from ai_journey.kernel_launch_io import canonical_json_bytes
from ai_journey.retro_config import RetroError, load_config
from ai_journey.retro_git import (
    RetroUnavailableError,
    git_environment,
    locate_git_dir,
    run_git,
)
from ai_journey.retro_history import pull_request_subject
from ai_journey.retro_pulls import branch_days, subject_days
from ai_journey.retro_report import DIGEST_FIELD, build_from_file, seal_report
from ai_journey.retro_verify import (
    RetroVerificationError,
    load_report,
    verify_report,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-retrospective.json"
CONFIG = load_config(PATH)


@pytest.fixture(scope="module")
def ledger(tmp_path_factory):
    """A sealed report of the small repository, with its config and path.

    The tests only read the repository, so they share one copy.
    """

    builder, path = small_ledger(tmp_path_factory.mktemp("ledger") / "repo")
    config, report = build_from_file(path)
    return builder, path, config, seal_report(report)


def resealed(report, change):
    changed = copy.deepcopy(report)
    change(changed)
    changed.pop(DIGEST_FIELD)
    return seal_report(changed)


def write(path, report):
    path.write_bytes(canonical_json_bytes(report) + b"\n")
    return path


def test_a_sealed_small_report_verifies_and_loads(ledger, tmp_path):
    _, path, config, report = ledger

    assert verify_report(report, config=config, start=path.parent) is config
    target = write(tmp_path / "ledger.json", report)
    assert load_report(target, config=config, start=path.parent) == report


def set_path(report, keys, value):
    node = report
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


TAMPERS = (
    (("summary", "commits"), 4, "summary.commits does not match"),
    (("commit", "tree"), "0" * 40, "commit.tree does not match"),
    (("history", "root_commits"), True, "history.root_commits does not match"),
    (("days", 71, "rows"), "both", r"days\[71\].rows does not match"),
    (("rows", "progress_only"), [], "rows.progress_only rows do not match"),
    (("phases", 4, "commits"), 3, r"phases\[4\].commits does not match"),
    (
        ("pull_requests", "days", 0, "days_behind"),
        0,
        r"pull_requests.days\[0\].days_behind does not match",
    ),
    (("head", "ci_jobs"), 3, "head.ci_jobs does not match"),
    (
        ("gaps", "sections", 0, "sentences", 0),
        "Ajay must still watch the Day 72 lecture.",
        r"gaps.sections\[0\].sentences\[0\] does not match",
    ),
    (
        ("evidence_boundary", "network_used"),
        True,
        "evidence_boundary.network_used does not match",
    ),
    (("rules", "source"), "Trust me.", "rules.source does not match"),
    (("config_sha256",), "0" * 64, "config_sha256 does not match the config"),
    (("kind",), "other", "report kind is not"),
    (("schema_version",), True, "unsupported report schema_version"),
)


@pytest.mark.parametrize(("keys", "value", "message"), TAMPERS)
def test_a_resealed_change_names_the_first_field_that_differs(
    ledger, keys, value, message
):
    _, path, config, report = ledger
    changed = resealed(report, lambda item: set_path(item, keys, value))

    with pytest.raises(RetroVerificationError, match=message):
        verify_report(changed, config=config, start=path.parent)


def test_a_change_without_a_new_seal_and_a_wrong_field_set_are_refused(ledger):
    _, path, config, report = ledger
    changed = copy.deepcopy(report)
    changed["summary"]["commits"] = 4

    with pytest.raises(RetroVerificationError, match="digest does not match"):
        verify_report(changed, config=config, start=path.parent)
    for broken in (
        {key: value for key, value in report.items() if key != "gaps"},
        {**report, "extra": 1},
        [report],
    ):
        with pytest.raises(RetroVerificationError, match="fields do not match"):
            verify_report(broken, config=config, start=path.parent)
    with pytest.raises(TypeError, match="RetroConfig"):
        verify_report(report, config=config.to_mapping(), start=path.parent)


def test_the_report_must_come_from_the_config_file(ledger):
    _, path, _, report = ledger
    changed = resealed(
        report, lambda item: item["config"].update(statement="Another ledger.")
    )

    with pytest.raises(RetroVerificationError, match="not built from this config"):
        verify_report(changed, config=load_config(path), start=path.parent)
    broken = resealed(report, lambda item: item["config"].update(commit="x"))
    with pytest.raises(RetroVerificationError, match="embedded config is invalid"):
        verify_report(broken, config=load_config(path), start=path.parent)


def test_the_last_check_is_a_fresh_build_byte_for_byte(ledger, monkeypatch):
    _, path, config, report = ledger
    real = retro_verify.build_report

    def drifted(config, repository):
        built = real(config, repository)
        built["evidence_boundary"] = {**built["evidence_boundary"], "statement": "x"}
        return built

    monkeypatch.setattr(retro_verify, "build_report", drifted)
    with pytest.raises(RetroVerificationError, match="differs from a fresh build"):
        verify_report(report, config=config, start=path.parent)


def test_a_repository_that_the_independent_reader_refuses_is_a_rejection(
    ledger, monkeypatch
):
    _, path, config, report = ledger

    def broken(payload):
        raise ValueError("the readiness file is not JSON")

    monkeypatch.setattr(retro_verify, "_readiness", broken)
    with pytest.raises(RetroVerificationError, match="cannot rebuild the report"):
        verify_report(report, config=config, start=path.parent)


def test_the_loader_refuses_bytes_that_are_not_a_canonical_report(ledger, tmp_path):
    _, path, config, report = ledger
    pretty = tmp_path / "pretty.json"
    pretty.write_text(json.dumps(report, indent=2) + "\n")

    with pytest.raises(RetroVerificationError, match="not canonical JSON"):
        load_report(pretty, config=config, start=path.parent)
    for name, payload, message in (
        ("list.json", b"[]\n", "must be a JSON object"),
        ("bad.json", b"{,}\n", "not strict"),
        ("twice.json", b'{"a": 1, "a": 2}\n', "not strict"),
    ):
        target = tmp_path / name
        target.write_bytes(payload)
        with pytest.raises(RetroVerificationError, match=message):
            load_report(target, config=config, start=path.parent)
    with pytest.raises(RetroError) as caught:
        load_report(tmp_path / "missing.json", config=config, start=path.parent)
    assert not isinstance(caught.value, RetroVerificationError)


def test_a_shallow_clone_or_a_clone_without_the_pin_is_unavailable(ledger, tmp_path):
    builder, path, config, report = ledger
    clone = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", builder.path.as_uri(), str(clone)],
        check=True,
        env={
            **git_environment(),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        capture_output=True,
    )

    with pytest.raises(RetroUnavailableError, match="shallow or broken"):
        verify_report(report, config=config, start=clone)
    other = RepoBuilder(tmp_path / "other")
    other.commit("Initial commit")
    with pytest.raises(RetroUnavailableError, match="is not in this clone"):
        verify_report(report, config=config, start=other.path)


def test_a_partial_clone_that_lacks_a_tree_or_a_blob_is_unavailable(ledger, tmp_path):
    builder, _, config, report = ledger

    for spec, missing in (("blob:none", "the blob of"), ("tree:0", "the tree")):
        clone = partial_clone(builder, spec, tmp_path / spec.replace(":", "-"))
        with pytest.raises(RetroUnavailableError, match=missing) as caught:
            verify_report(report, config=config, start=clone)
        assert "without --filter" in str(caught.value), spec


def test_the_subject_rule_matches_git_on_a_raw_message(tmp_path):
    builder = RepoBuilder(tmp_path / "repo")
    message = tmp_path / "message.txt"
    message.write_bytes(
        b"\n\n  Leading spaces stay  \r\nthe second line\t\n \t\nThe body.\n"
    )
    builder.git(
        "commit", "-q", "--allow-empty", "--cleanup=verbatim", "-F", str(message)
    )
    git_dir = locate_git_dir(builder.path)
    raw = run_git(["cat-file", "commit", "HEAD"], git_dir=git_dir)
    parsed = retro_verify._parse_commit(builder.head(), raw)
    expected = run_git(["log", "-1", "--format=%s"], git_dir=git_dir)

    assert parsed["subject"] == expected.decode().removesuffix("\n")
    assert parsed["subject"] == "  Leading spaces stay the second line"
    assert parsed["parents"] == () and parsed["time"] > 0


def test_a_raw_signed_merge_gives_its_parents_time_and_subject():
    raw = (
        b"tree " + b"a" * 40 + b"\nparent " + b"b" * 40 + b"\nparent " + b"c" * 40
        + b"\nauthor A Person <a@example.invalid> 1796573118 +0530"
        b"\ncommitter C Person <c@example.invalid> 1796573118 +0530"
        b"\ngpgsig -----BEGIN PGP SIGNATURE-----\n \n abc\n -----END PGP SIGNATURE-----"
        b"\n\nMerge pull request #1 from owner/day-1\n\nThe body.\n"
    )  # fmt: skip
    parsed = retro_verify._parse_commit("d" * 40, raw)

    assert parsed == {
        "sha": "d" * 40,
        "tree": "a" * 40,
        "parents": ("b" * 40, "c" * 40),
        "time": 1796573118,
        "subject": "Merge pull request #1 from owner/day-1",
    }
    for broken in (
        raw.replace(b"\n\n", b"\n"),
        raw.replace(b"1796573118 +0530\nc", b"x +0530\nc"),
    ):
        with pytest.raises(RetroError):
            retro_verify._parse_commit("d" * 40, broken)


BRANCHES = (
    "engineering/2026-12-06-day-89-radix-cache",
    "engineering/2026-12-04-days-86-87-paged-kv-serving",
    "someday-71",
    "day-710",
    "day-7100",
    "days-87-86",
    "days-1-40",
    "days-1-32",
    "x-day-5-day-6",
    "Day-71",
    "day-71a",
    "days-12-15x",
    "days-012-013",
    "day-",
    "days-5-",
    "a/day-3/days-4-5",
    "day-1day-2",
)
SUBJECTS = (
    "Reuse the Day 74 ceilings",
    "Add the Day 74's notes",
    "Fix Day 7a",
    "MyDay 5",
    "Day Day 5",
    "Day 1000",
    "(Day 12)",
    "Day 12-13",
    "Days 0-11",
    "Sunday 7",
    "Day7",
    "éDay 9",
)
PULL_SUBJECTS = (
    "Merge pull request #122 from owner/engineering/2026-12-06-day-89-radix-cache",
    "Merge pull request #74 from owner/owner-patch-1",
    "Merge pull request #0 from owner/x",
    "Merge pull request #012 from owner/x",
    "Merge pull request #12345678 from owner/x",
    "Merge pull request #12 from owner",
    "Merge pull request #12 from owner/x y",
    "Merge pull request #12 from -owner/x",
    "Merge pull request #12 from own_er/x",
    "Merge pull request #12  from owner/x",
    "Merge pull request #12 from owner/" + "b" * 201,
    "Merge branch 'main' into day-73",
)


def test_the_independent_parsers_agree_with_the_ledger_code():
    for branch in BRANCHES:
        assert retro_verify._branch_days(branch) == branch_days(branch), branch
    for subject in SUBJECTS:
        assert retro_verify._subject_days([subject]) == subject_days([subject])
    for subject in PULL_SUBJECTS:
        assert retro_verify._pull_request(subject) == pull_request_subject(subject)


@pytest.fixture(scope="module")
def pinned():
    return seal_report(build_from_file(PATH)[1])


def test_the_pinned_report_verifies_from_its_canonical_file(pinned, tmp_path):
    target = write(tmp_path / "ledger.json", pinned)

    assert load_report(target, config=CONFIG, start=PATH.parent) == pinned
    expected = retro_verify._recompute(pinned["config"], PATH.parent)
    assert sorted(expected) == sorted(
        key for key in pinned if key not in retro_verify._FIXED_FIELDS
    )
