"""Tests of the independent verifier of a Day 90 audit report."""

import ast
import copy
import inspect
import json

import pytest

from ai_journey import platform_release_report, platform_release_verify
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
PAGED_SEAL = CONFIG.step("paged-kv-waste").seal
OTHER_SEAL = "0" * 64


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


def test_the_verifier_uses_no_check_of_the_builder_or_the_host():
    tree = ast.parse(inspect.getsource(platform_release_verify))
    imported = {
        (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    report = "platform_release_report"
    assert {name for module, name in imported if module == report} == {
        "PROJECT",
        "REPORT",
        "REPORT_FIELDS",
        "SCHEMA_VERSION",
        "build_report",
        "facts_of",
    }
    assert not any(module == "platform_release_host" for module, _ in imported)


def other_seal(line):
    return line.replace(PAGED_SEAL, OTHER_SEAL)


def line_edit(identifier, change):
    def edit(facts):
        item = facts["steps"][step_index(identifier)]
        item["last_stdout_line"] = change(item["last_stdout_line"])

    return edit


def json_edit(**changes):
    def change(line):
        return json.dumps({**json.loads(line), **changes}, sort_keys=True)

    return change


def wheel_twice(facts):
    facts["pip_freeze"].insert(1, facts["pip_freeze"][0])


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        (
            line_edit("serving-recovery-run", json_edit(recovered=False, requests=47)),
            "serving-recovery-run field recovered is not true",
        ),
        (
            line_edit("serving-recovery-run", json_edit(requests=True)),
            "field requests is not 48",
        ),
        (
            line_edit("serving-recovery-verify", json_edit(report_sha256=OTHER_SEAL)),
            "does not print the seal of serving-recovery-run",
        ),
        (
            line_edit("paged-kv-waste", other_seal),
            "paged-kv-waste does not print its pinned seal",
        ),
        (
            line_edit("telemetry-dashboard", lambda line: "dashboard ready"),
            "telemetry-dashboard does not print its pinned seal",
        ),
        (
            line_edit(
                "probe-isolation", json_edit(prefix_differs_from_base_prefix=False)
            ),
            "prefix_differs_from_base_prefix is not true",
        ),
        (
            line_edit("probe-isolation", json_edit(torch_found=True)),
            "torch_found is not false",
        ),
        (
            line_edit("probe-isolation", json_edit(path_entries_in_repository=1)),
            "path_entries_in_repository is not 0",
        ),
        (
            line_edit(
                "probe-isolation",
                json_edit(ai_journey_file="../../src/ai_journey/__init__.py"),
            ),
            "site-packages of the new venv",
        ),
        (
            lambda facts: facts["pip_freeze"].remove("numpy==1.26.4"),
            "numpy that the probe loaded",
        ),
        (lambda facts: facts["pip_freeze"].pop(0), "built wheel once"),
        (wheel_twice, "built wheel once"),
    ),
)
def test_the_verifier_rejects_what_a_broken_builder_passes(monkeypatch, edit, message):
    # With these checks of the builder broken, the derivation of the verifier
    # agrees with any line. So only the own checks of the verifier can refuse.
    monkeypatch.setattr(
        platform_release_report, "_component_problem", lambda *arguments: None
    )
    monkeypatch.setattr(platform_release_report, "_setup_problem", lambda *a: None)
    monkeypatch.setattr(platform_release_report, "isolated", lambda probe: True)
    report = report_of(edit)
    assert report["summary"]["passed_all"] is True

    with pytest.raises(PlatformReleaseVerificationError, match=message):
        verify_report(report, CONFIG)


def test_the_verifier_reads_each_seal_and_the_summary_again(monkeypatch):
    real_seal = platform_release_report.observed_seal

    def named(line):
        return PAGED_SEAL if line and OTHER_SEAL in line else real_seal(line)

    monkeypatch.setattr(platform_release_report, "observed_seal", named)
    edit = line_edit("paged-kv-waste", other_seal)
    with pytest.raises(
        PlatformReleaseVerificationError,
        match="paged-kv-waste records another seal than its last line names",
    ):
        verify_report(report_of(edit), CONFIG)

    monkeypatch.undo()
    real_summary = platform_release_report._summary
    monkeypatch.setattr(
        platform_release_report,
        "_summary",
        lambda *arguments: {**real_summary(*arguments), "pinned_seals_matched": 13},
    )
    with pytest.raises(PlatformReleaseVerificationError, match="summary does not show"):
        verify_report(report_of(), CONFIG)


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        (wheel_twice, "built wheel once"),
        (
            lambda facts: facts["pip_freeze"].insert(1, "torch==2.15.0"),
            "the pip freeze names torch",
        ),
        (
            line_edit("pip-freeze", lambda line: "pip==24.0"),
            "not the output of the pip-freeze step",
        ),
    ),
)
def test_a_freeze_that_the_builder_accepts_can_still_be_rejected(edit, message):
    report = report_of(edit)
    assert report["summary"]["passed_all"] is True

    with pytest.raises(PlatformReleaseVerificationError, match=message):
        verify_report(report, CONFIG)


def test_the_own_derivation_of_the_verifier_compares_canonical_bytes():
    report = report_of()
    seals = platform_release_verify._check_lines(report, CONFIG)
    probe = copy.deepcopy(report["environment"])
    own = platform_release_verify._check_own_derivation

    own(report, CONFIG, seals, probe)
    for change in (
        lambda edited: edited["steps"][0].update(seal=PAGED_SEAL),
        lambda edited: edited["steps"][-1].update(reason="late"),
        lambda edited: edited["environment"].update(numpy_version="1.0.0"),
        lambda edited: edited["summary"].update(skipped=1),
    ):
        edited = copy.deepcopy(report)
        change(edited)
        with pytest.raises(PlatformReleaseVerificationError, match="this verifier"):
            own(edited, CONFIG, seals, probe)
    with pytest.raises(PlatformReleaseVerificationError, match="this verifier"):
        own(report, CONFIG, {**seals, "paged-kv-waste": OTHER_SEAL}, probe)
