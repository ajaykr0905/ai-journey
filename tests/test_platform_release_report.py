"""Tests of the derived fields and the seal of a Day 90 audit report."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from ai_journey.kernel_launch_io import canonical_sha256
from ai_journey.platform_release_config import SETUP_STEPS, load_config
from ai_journey.platform_release_io import PlatformReleaseError
from ai_journey.platform_release_report import (
    EVIDENCE_BOUNDARY,
    FACT_FIELDS,
    REPORT_FIELDS,
    STEP_FACT_FIELDS,
    blocking_step,
    build_report,
    derive_steps,
    facts_of,
    observed_seal,
)
from test_platform_release_host import ISOLATED

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-90-platform-release.json")
WHEEL = {
    "file": "ajay_ai_journey-0.1.0-py3-none-any.whl",
    "sha256": "1" * 64,
    "bytes": 4096,
    "source_date_epoch": 1796600000,
}
NUMPY = {
    "file": "numpy-1.26.4-cp311-cp311-macosx_11_0_arm64.whl",
    "sha256": "2" * 64,
    "bytes": 13997127,
}
PYTHON = "{home}/py/bin/python"
SETUP_ARGV = {
    "source-archive": [
        "/usr/bin/git",
        "-C",
        "{repository}",
        "archive",
        "--format=tar",
        "--output={output}/source.tar",
        "HEAD",
    ],
    "build-wheel": [
        PYTHON,
        "-m",
        "build",
        "--wheel",
        "--no-isolation",
        "--outdir",
        "{output}/dist",
        "{source}",
    ],
    "create-venv": [PYTHON, "-m", "venv", "{venv}"],
    "install-wheel": [
        "{venv}/bin/python",
        "-m",
        "pip",
        "install",
        "--no-deps",
        "--no-index",
        "--no-cache-dir",
        "--disable-pip-version-check",
        "--no-input",
        f"{{output}}/dist/{WHEEL['file']}",
    ],
    "install-numpy": [
        "{venv}/bin/python",
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--disable-pip-version-check",
        "--no-input",
        "--only-binary=:all:",
        "--no-index",
        "--find-links",
        "{wheelhouse}",
        "numpy>=1.24,<2",
    ],
    "probe-isolation": [
        "{venv}/bin/python",
        "{output}/isolation_probe.py",
        "{repository}",
        "{home}/py/lib/python3.11/site-packages",
    ],
    "pip-freeze": [
        "{venv}/bin/python",
        "-m",
        "pip",
        "freeze",
        "--all",
        "--disable-pip-version-check",
    ],
}
FREEZE = [
    f"ajay-ai-journey @ file://{{output}}/dist/{WHEEL['file']}#sha256={WHEEL['sha256']}",
    "numpy==1.26.4",
    "pip==24.0",
    "setuptools==79.0.1",
]


def ran(identifier, kind, component, argv, line, *, code=0, error=None):
    return {
        "id": identifier,
        "kind": kind,
        "component": component,
        "argv": argv,
        "ran": True,
        "exit_code": code,
        "error": error,
        "elapsed_seconds": 0.25,
        "last_stdout_line": line,
        "last_stderr_line": None,
    }


def nest(target, key, value):
    *parents, last = key.split(".")
    for part in parents:
        target = target.setdefault(part, {})
    target[last] = value


def component_line(step, seals):
    """A last stdout line that passes each check of a config step."""

    if step.seal is not None:
        seal = step.seal
    elif step.same_seal_as is not None:
        seal = seals[step.same_seal_as]
    else:
        seal = hashlib.sha256(step.id.encode()).hexdigest()
    seals[step.id] = seal
    if step.fields is None:
        return f"{step.id.replace('-', '_')}={seal} config={{source}}/config/x.json"
    payload = {"report_sha256": seal}
    for key, value in step.fields:
        nest(payload, key, value)
    return json.dumps(payload, sort_keys=True)


def passing_facts(config=CONFIG):
    lines = {
        "probe-isolation": json.dumps(ISOLATED, sort_keys=True),
        "pip-freeze": FREEZE[-1],
    }
    steps = [
        ran(item, "setup", None, SETUP_ARGV[item], lines.get(item, "done"))
        for item in SETUP_STEPS
    ]
    seals = {}
    for step in config.steps:
        argv = [f"{{venv}}/bin/{step.command}", *step.args]
        steps.append(
            ran(step.id, "component", step.component, argv, component_line(step, seals))
        )
    return {
        "commit": {
            "commit": "a" * 40,
            "tree": "b" * 40,
            "commit_time": WHEEL["source_date_epoch"],
            "dirty": False,
            "dirty_entries": 0,
        },
        "host": {
            "system": "Darwin",
            "release": "27.2.0",
            "platform": "macOS-27.2.1-arm64-arm-64bit",
            "machine": "arm64",
            "cpu_count": 11,
            "cpu_model": "Apple M3 Pro",
            "cpu_model_source": "sysctl machdep.cpu.brand_string",
            "memory_bytes": 19327352832,
            "memory_source": "sysctl hw.memsize",
        },
        "audit_python": {
            "version": "3.11.14",
            "implementation": "CPython",
            "in_virtual_environment": True,
            "build_version": "1.2.2.post1",
            "setuptools_version": "84.2.1",
        },
        "wheel": dict(WHEEL),
        "numpy_source": {
            "kind": "find-links",
            "requirement": "numpy>=1.24,<2",
            "index_url": None,
            "wheels": [dict(NUMPY)],
        },
        "pip_freeze": list(FREEZE),
        "step_environment": {
            "cwd": "{work}",
            "PATH": "{venv}/bin",
            "HOME": "{output}/home",
            "TMPDIR": "{output}/tmp",
            "variables": ["HOME", "PATH", "PIP_CONFIG_FILE", "PYTHONUTF8", "TMPDIR"],
        },
        "started_utc": "2026-12-07T05:20:03Z",
        "finished_utc": "2026-12-07T05:21:10Z",
        "load_average_before": [2.5, 2.25, 2.0],
        "load_average_after": [3.0, 2.5, 2.1],
        "steps": steps,
    }


def step_index(identifier):
    return [*SETUP_STEPS, *(step.id for step in CONFIG.steps)].index(identifier)


def fail_step(facts, identifier, **changes):
    """Change one step, then mark each step that depends on it as not run."""

    steps = facts["steps"]
    steps[step_index(identifier)].update(changes)
    for index in range(step_index(identifier) + 1, len(steps)):
        records, _ = derive_steps(
            CONFIG,
            steps[:index],
            wheel=facts["wheel"],
            pip_freeze=facts["pip_freeze"],
        )
        statuses = {item["id"]: item["status"] for item in records}
        if blocking_step(steps[index]["id"], CONFIG, statuses) is not None:
            steps[index].update(
                ran=False,
                exit_code=None,
                error=None,
                elapsed_seconds=None,
                last_stdout_line=None,
                last_stderr_line=None,
            )
    return facts


def by_id(report):
    return {item["id"]: item for item in report["steps"]}


def test_a_passing_audit_derives_a_sealed_passing_report():
    report = build_report(CONFIG, passing_facts())

    assert set(report) == REPORT_FIELDS
    assert report["summary"] == {
        "steps": 29,
        "passed": 29,
        "failed": 0,
        "skipped": 0,
        "pinned_seals": 14,
        "pinned_seals_matched": 14,
        "isolated": True,
        "torch_found": False,
        "passed_all": True,
    }
    assert report["environment"] == ISOLATED
    assert report["evidence_boundary"] == EVIDENCE_BOUNDARY
    assert report["config"]["sha256"] == CONFIG.fingerprint()
    body = {key: value for key, value in report.items() if key != "report_sha256"}
    assert report["report_sha256"] == canonical_sha256(body)
    assert build_report(CONFIG, passing_facts()) == report
    steps = by_id(report)
    assert steps["paged-kv-waste"]["seal"] == CONFIG.step("paged-kv-waste").seal
    assert steps["build-wheel"]["seal"] is None
    assert {item["reason"] for item in report["steps"]} == {None}


def test_the_facts_of_a_report_derive_the_same_report():
    facts = passing_facts()
    report = build_report(CONFIG, facts)

    assert facts_of(report) == facts
    assert build_report(CONFIG, facts_of(report)) == report
    assert set(FACT_FIELDS) < REPORT_FIELDS
    assert all(set(STEP_FACT_FIELDS) < set(item) for item in report["steps"])


def test_a_failed_component_skips_each_step_that_depends_on_it():
    facts = fail_step(passing_facts(), "serving-recovery-run", exit_code=3)

    report = build_report(CONFIG, facts)
    steps = by_id(report)

    assert steps["serving-recovery-run"]["status"] == "failed"
    assert steps["serving-recovery-run"]["reason"] == "exit code 3"
    assert steps["serving-recovery-verify"]["status"] == "skipped"
    assert steps["serving-recovery-verify"]["reason"] == (
        "serving-recovery-run did not pass"
    )
    assert steps["telemetry-metrics-export"]["status"] == "skipped"
    assert steps["telemetry-metrics-export"]["reason"] == (
        "serving-recovery-verify did not pass"
    )
    assert steps["worker-recovery-run"]["status"] == "passed"
    assert steps["telemetry-dashboard"]["status"] == "passed"
    assert (report["summary"]["failed"], report["summary"]["skipped"]) == (1, 5)
    assert report["summary"]["passed_all"] is False


def test_a_failed_setup_step_skips_each_later_step():
    facts = fail_step(passing_facts(), "install-numpy", exit_code=1)

    report = build_report(CONFIG, facts)

    assert report["summary"]["passed"] == 4
    assert report["summary"]["failed"] == 1
    assert report["summary"]["skipped"] == 24
    assert report["environment"] is None
    assert report["summary"]["isolated"] is False
    assert report["summary"]["torch_found"] is None
    assert by_id(report)["paged-kv-waste"]["reason"] == "install-numpy did not pass"


def line_of(identifier):
    return passing_facts()["steps"][step_index(identifier)]["last_stdout_line"]


@pytest.mark.parametrize(
    ("identifier", "line", "reason"),
    (
        ("paged-kv-waste", "paged_kv_report=" + "0" * 64, "pinned seal"),
        ("paged-kv-verify", "verified_paged_kv=1", "pinned seal"),
        ("serving-recovery-run", "recovered", "not a JSON object"),
        (
            "serving-recovery-run",
            line_of("serving-recovery-run").replace('"recovered": true', '"x": 1'),
            "no field recovered",
        ),
        (
            "serving-recovery-run",
            line_of("serving-recovery-run").replace(
                '"duplicate_executions": 0', '"duplicate_executions": false'
            ),
            "field duplicate_executions is false, not 0",
        ),
        ("serving-recovery-run", "[" * 5000 + "]" * 5000, "not a JSON object"),
        ("paged-kv-waste", "[" * 5000 + "]" * 5000, "pinned seal"),
        (
            "worker-recovery-run",
            line_of("worker-recovery-run").replace(
                '"final_items": 20', '"final_items": 19'
            ),
            "field loss_assessment.final_items is 19, not 20",
        ),
        (
            "serving-recovery-verify",
            line_of("serving-recovery-verify").replace(
                hashlib.sha256(b"serving-recovery-run").hexdigest(), "3" * 64
            ),
            "not the seal of serving-recovery-run",
        ),
    ),
)
def test_each_check_of_a_component_step_can_fail_it(identifier, line, reason):
    facts = fail_step(passing_facts(), identifier, last_stdout_line=line)

    step = by_id(build_report(CONFIG, facts))[identifier]

    assert step["status"] == "failed"
    assert reason in step["reason"]


def test_an_error_fails_a_step_with_its_own_words():
    facts = fail_step(
        passing_facts(),
        "radix-cache-schedule",
        exit_code=None,
        error="did not finish in 600 s",
        last_stdout_line=None,
    )

    step = by_id(build_report(CONFIG, facts))["radix-cache-schedule"]

    assert (step["status"], step["reason"]) == ("failed", "did not finish in 600 s")


@pytest.mark.parametrize(
    ("identifier", "edit", "reason"),
    (
        ("build-wheel", lambda facts: facts.update(wheel=None), "no single wheel"),
        (
            "probe-isolation",
            lambda facts: facts["steps"][5].update(last_stdout_line="{}"),
            "no valid JSON line",
        ),
        (
            "probe-isolation",
            lambda facts: facts["steps"][5].update(
                last_stdout_line=json.dumps({**ISOLATED, "ai_journey_in_prefix": False})
            ),
            "no isolated environment",
        ),
        (
            "probe-isolation",
            lambda facts: facts["steps"][5].update(
                last_stdout_line=json.dumps({**ISOLATED, "torch_found": True})
            ),
            "torch is importable",
        ),
        (
            "pip-freeze",
            lambda facts: facts.update(pip_freeze=FREEZE[1:]),
            "does not name the built wheel",
        ),
        (
            "pip-freeze",
            lambda facts: facts.update(pip_freeze=[FREEZE[0], "numpy==1.26.3"]),
            "numpy that the probe loaded",
        ),
    ),
)
def test_each_check_of_a_setup_step_can_fail_it(identifier, edit, reason):
    facts = passing_facts()
    edit(facts)
    facts = fail_step(facts, identifier)

    report = build_report(CONFIG, facts)
    step = by_id(report)[identifier]

    assert step["status"] == "failed"
    assert reason in step["reason"]
    assert report["summary"]["passed_all"] is False


def test_a_partial_list_of_steps_derives_while_the_runner_works():
    facts = passing_facts()

    records, probe = derive_steps(
        CONFIG, facts["steps"][:6], wheel=facts["wheel"], pip_freeze=[]
    )

    assert [item["status"] for item in records] == ["passed"] * 6
    assert probe == ISOLATED
    with pytest.raises(PlatformReleaseError, match="next step must be build-wheel"):
        derive_steps(
            CONFIG, [facts["steps"][0], facts["steps"][2]], wheel=None, pip_freeze=[]
        )


def test_the_blocking_step_follows_setup_order_and_after():
    passed = dict.fromkeys(SETUP_STEPS, "passed")

    assert blocking_step("source-archive", CONFIG, {}) is None
    assert blocking_step("create-venv", CONFIG, {"source-archive": "passed"}) == (
        "build-wheel"
    )
    assert blocking_step("paged-kv-waste", CONFIG, passed) is None
    assert blocking_step("paged-kv-verify", CONFIG, passed) == "paged-kv-waste"
    assert blocking_step(
        "paged-kv-verify", CONFIG, {**passed, "paged-kv-waste": "failed"}
    ) == ("paged-kv-waste")


def test_the_observed_seal_reads_json_and_key_value_lines():
    seal = "4a" * 32

    assert observed_seal(None) is None
    assert observed_seal(json.dumps({"report_sha256": seal})) == seal
    assert observed_seal(json.dumps({"report_sha256": "x"})) is None
    assert observed_seal(json.dumps({"seal": seal})) is None
    assert observed_seal(f"verified_x={seal} config_sha256={'5' * 64}") == seal
    assert observed_seal(f"={seal} b={seal}") == seal
    assert observed_seal(f"x={seal.upper()}") is None
    assert observed_seal("plain words") is None
    assert observed_seal("[" * 5000 + "]" * 5000) is None


def change(*path, value):
    def edit(facts):
        target = facts
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return edit


def skip_without_blocker(facts):
    facts["steps"][-1].update(
        ran=False,
        exit_code=None,
        error=None,
        elapsed_seconds=None,
        last_stdout_line=None,
        last_stderr_line=None,
    )


def run_after_failure(facts):
    fail_step(facts, "telemetry-dashboard", exit_code=1)
    facts["steps"][-1].update(passing_facts()["steps"][-1])


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        (change("extra", value=1), "fields mismatch"),
        (change("commit", "dirty", value=True), "dirty must be true"),
        (change("commit", "commit", value="HEAD"), "git object id"),
        (change("host", "cpu_model_source", value="guess"), "cpu_model_source"),
        (change("host", "memory_source", value=None), "memory_source"),
        (change("host", "cpu_count", value=0), "positive"),
        (change("audit_python", "build_version", value="new"), "version"),
        (change("wheel", "source_date_epoch", value=1), "commit time"),
        (change("wheel", "file", value="ajay.tar.gz"), "wheel file name"),
        (change("wheel", "sha256", value="A" * 64), "hex"),
        (change("numpy_source", "kind", value="cache"), "find-links or index"),
        (change("numpy_source", "requirement", value="numpy"), "requirement"),
        (change("numpy_source", "index_url", value="https://x.org"), "no index"),
        (change("numpy_source", "wheels", value=[]), "1 to 16"),
        (change("pip_freeze", value="numpy==1.26.4"), "list"),
        (change("step_environment", "variables", value=["PATH"]), "variable names"),
        (change("step_environment", "variables", value=[{"a": 1}]), "variable names"),
        (change("step_environment", "variables", value=["HOME", 1]), "variable names"),
        (change("started_utc", value="2026-12-07 05:20"), "UTC time"),
        (change("finished_utc", value="2026-12-07T05:20:02Z"), "before"),
        (change("load_average_after", value=[1.0]), "3 numbers"),
        (change("steps", value=[]), "each setup step"),
        (change("steps", 0, "id", value="build-wheel"), "next step"),
        (change("steps", 0, "kind", value="component"), "setup step"),
        (change("steps", 7, "component", value="day-1"), "component step"),
        (change("steps", 7, "argv", value=[]), "1 to 64"),
        (change("steps", 7, "ran", value=1), "boolean"),
        (change("steps", 7, "exit_code", value="0"), "integer"),
        (change("steps", 7, "exit_code", value=None), "exit code or an error"),
        (change("steps", 7, "last_stdout_line", value=" x"), "stripped line"),
        (change("steps", 7, "elapsed_seconds", value=-1), "non-negative"),
        (change("steps", 7, "ran", value=False), "must hold no result"),
        (skip_without_blocker, "each step before it passed"),
        (run_after_failure, "ran after telemetry-dashboard failed"),
    ),
)
def test_facts_that_break_the_contract_are_refused(edit, message):
    facts = passing_facts()
    edit(facts)

    with pytest.raises(PlatformReleaseError, match=message):
        build_report(CONFIG, facts)


def test_an_index_source_names_the_config_index_and_no_wheel():
    facts = passing_facts()
    facts["numpy_source"] = {
        "kind": "index",
        "requirement": "numpy>=1.24,<2",
        "index_url": "https://pypi.org/simple",
        "wheels": [],
    }

    assert build_report(CONFIG, facts)["numpy_source"]["kind"] == "index"
    facts["numpy_source"]["wheels"] = [dict(NUMPY)]
    with pytest.raises(PlatformReleaseError, match="no wheel"):
        build_report(CONFIG, facts)


def test_a_report_does_not_change_its_facts():
    facts = passing_facts()
    before = copy.deepcopy(facts)

    build_report(CONFIG, facts)

    assert facts == before
