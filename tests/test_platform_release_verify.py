"""Tests of the independent verifier of a Day 90 audit report."""

import copy
import json

import pytest

from ai_journey.kernel_launch_io import canonical_sha256
from ai_journey.platform_release_config import parse_config
from ai_journey.platform_release_io import (
    PlatformReleaseError,
    PlatformReleaseVerificationError,
)
from ai_journey.platform_release_report import build_report
from ai_journey.platform_release_verify import (
    load_report,
    report_bytes,
    verified_line,
    verify_report,
)
from test_platform_release_report import (
    CONFIG,
    SETUP_ARGV,
    WHEEL,
    fail_step,
    passing_facts,
    step_index,
)


# A JSON array nested 5000 deep: json.loads raises RecursionError on it.
DEEP = "[" * 5000 + "]" * 5000
# A probe line, a line with a pinned seal and a line with config fields.
DEEP_LINE_STEPS = ("probe-isolation", "paged-kv-waste", "serving-recovery-run")


def reseal(report):
    body = {key: value for key, value in report.items() if key != "report_sha256"}
    report["report_sha256"] = canonical_sha256(body)
    return report


def report_of(edit=None):
    facts = passing_facts()
    if edit is not None:
        edit(facts)
    return build_report(CONFIG, facts)


def test_a_passing_report_verifies_and_names_its_summary():
    report = report_of()

    facts = verify_report(report, CONFIG, payload=report_bytes(report))

    assert facts == {
        "report_sha256": report["report_sha256"],
        "steps": 29,
        "passed": 29,
        "pinned_seals": "14/14",
        "commit": "a" * 40,
        "wheel_sha256": WHEEL["sha256"],
        "numpy_source": "find-links",
    }
    assert verified_line(facts) == (
        f"verified_platform_audit={report['report_sha256']} steps=29 passed=29 "
        f"pinned_seals=14/14 commit={'a' * 12} wheel_sha256={WHEEL['sha256']} "
        "numpy_source=find-links isolated=true"
    )


def test_a_report_file_must_be_canonical_json_and_one_newline():
    report = report_of()
    pretty = json.dumps(report, indent=2).encode("ascii")

    with pytest.raises(PlatformReleaseVerificationError, match="not canonical"):
        verify_report(report, CONFIG, payload=pretty)
    with pytest.raises(PlatformReleaseVerificationError, match="not canonical"):
        verify_report(report, CONFIG, payload=report_bytes(report).rstrip())


def test_an_edit_without_a_new_seal_is_refused():
    report = report_of()
    report["steps"][0]["elapsed_seconds"] = 9.0

    with pytest.raises(PlatformReleaseVerificationError, match="seal does not match"):
        verify_report(report, CONFIG)


def test_a_resealed_edit_of_a_fact_or_a_derived_field_is_refused():
    fact = report_of()
    fact["steps"][-1]["exit_code"] = 1
    derived = report_of()
    derived["summary"]["pinned_seals_matched"] = 13

    for report in (fact, derived):
        reseal(report)
        with pytest.raises(
            PlatformReleaseVerificationError, match="derived fields differ"
        ):
            verify_report(report, CONFIG)


def test_a_resealed_fact_that_breaks_the_contract_is_refused():
    report = report_of()
    report["commit"]["dirty_entries"] = 3
    reseal(report)

    with pytest.raises(PlatformReleaseVerificationError, match="break the audit"):
        verify_report(report, CONFIG)


def test_a_report_with_extra_or_missing_fields_is_refused():
    report = report_of()
    extra = reseal({**copy.deepcopy(report), "extra": 1})
    with pytest.raises(PlatformReleaseVerificationError, match="extra \\['extra'\\]"):
        verify_report(extra, CONFIG)

    missing = copy.deepcopy(report)
    del missing["summary"]
    with pytest.raises(
        PlatformReleaseVerificationError, match="missing \\['summary'\\]"
    ):
        verify_report(reseal(missing), CONFIG)


def test_a_report_of_another_kind_is_refused():
    report = report_of()
    report["report"] = "day-89-radix-cache"
    reseal(report)

    with pytest.raises(PlatformReleaseVerificationError, match="not a day-90"):
        verify_report(report, CONFIG)


def test_a_report_must_bind_the_given_config():
    other = parse_config({**CONFIG.to_mapping(), "statement": "Another plan."})

    with pytest.raises(PlatformReleaseVerificationError, match="another config"):
        verify_report(report_of(), other)


def test_a_sealed_report_of_a_failed_audit_is_rejected():
    def failed(facts):
        fail_step(facts, "radix-cache-schedule", exit_code=1)

    report = report_of(failed)

    with pytest.raises(
        PlatformReleaseVerificationError,
        match="radix-cache-schedule did not pass: exit code 1",
    ):
        verify_report(report, CONFIG)


def argv_edit(identifier, argv):
    def edit(facts):
        facts["steps"][step_index(identifier)]["argv"] = argv

    return edit


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        (
            argv_edit(
                "create-venv", [*SETUP_ARGV["create-venv"], "--system-site-packages"]
            ),
            "without system site packages",
        ),
        (
            argv_edit(
                "install-wheel",
                [a for a in SETUP_ARGV["install-wheel"] if a != "--no-deps"],
            ),
            "no deps and no index",
        ),
        (
            argv_edit(
                "install-wheel",
                [*SETUP_ARGV["install-wheel"][:-1], "{output}/other.whl"],
            ),
            "no deps and no index",
        ),
        (
            argv_edit(
                "install-numpy",
                [a for a in SETUP_ARGV["install-numpy"] if a != "--no-index"],
            ),
            "only the wheelhouse",
        ),
        (
            argv_edit("install-numpy", [*SETUP_ARGV["install-numpy"][:-1], "numpy"]),
            "numpy requirement",
        ),
        (
            argv_edit(
                "pip-freeze", ["{home}/py/bin/python", *SETUP_ARGV["pip-freeze"][1:]]
            ),
            "python of the new venv",
        ),
        (
            argv_edit("paged-kv-waste", ["ai-journey-paged-kv", "waste"]),
            "installed ai-journey-paged-kv",
        ),
        (
            lambda facts: facts["step_environment"].update(PATH="/usr/bin:{venv}/bin"),
            "PATH must be {venv}/bin",
        ),
        (
            lambda facts: facts["step_environment"].update(cwd="{repository}"),
            "cwd must be {work}",
        ),
    ),
)
def test_a_consistent_report_that_shows_no_isolation_is_rejected(edit, message):
    report = report_of(edit)

    with pytest.raises(PlatformReleaseVerificationError, match=message):
        verify_report(report, CONFIG)


def test_an_index_source_must_name_the_config_index():
    def index(facts):
        facts["numpy_source"] = {
            "kind": "index",
            "requirement": "numpy>=1.24,<2",
            "index_url": "https://pypi.org/simple",
            "wheels": [],
        }
        argv = SETUP_ARGV["install-numpy"][:8]
        argv += ["--index-url", "https://pypi.org/simple", "numpy>=1.24,<2"]
        facts["steps"][step_index("install-numpy")]["argv"] = argv

    report = report_of(index)
    assert verify_report(report, CONFIG)["numpy_source"] == "index"

    def other_index(facts):
        index(facts)
        argv = facts["steps"][step_index("install-numpy")]["argv"]
        argv[argv.index("https://pypi.org/simple")] = "https://mirror.example/simple"

    with pytest.raises(PlatformReleaseVerificationError, match="index of the config"):
        verify_report(report_of(other_index), CONFIG)


def test_a_report_file_is_read_strictly(tmp_path):
    path = tmp_path / "report.json"
    report = report_of()
    path.write_bytes(report_bytes(report))

    payload, value = load_report(path)
    assert value == report and payload == report_bytes(report)

    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(PlatformReleaseError, match="duplicate JSON key"):
        load_report(path)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(PlatformReleaseError, match="JSON object"):
        load_report(path)
    with pytest.raises(PlatformReleaseError):
        load_report(tmp_path / "missing.json")
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(PlatformReleaseError):
        load_report(link)


def test_a_resealed_fact_of_a_bad_type_is_rejected_not_invalid():
    for names in ([{"a": 1}], ["HOME", 1]):
        report = report_of()
        report["step_environment"]["variables"] = names
        reseal(report)

        with pytest.raises(PlatformReleaseVerificationError, match="variable names"):
            verify_report(report, CONFIG)


@pytest.mark.parametrize("identifier", DEEP_LINE_STEPS)
def test_a_resealed_report_with_a_deeply_nested_line_is_rejected(identifier):
    report = report_of()
    report["steps"][step_index(identifier)]["last_stdout_line"] = DEEP
    reseal(report)

    with pytest.raises(PlatformReleaseVerificationError, match="break the audit"):
        verify_report(report, CONFIG)
