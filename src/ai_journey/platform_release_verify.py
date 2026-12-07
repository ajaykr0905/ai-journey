"""The independent verifier of a sealed Day 90 audit report.

``verify_report`` trusts no derived field of the report. It runs these
checks in order:

1. The report holds exactly the report fields, and ``report_sha256`` seals
   the canonical JSON of the other fields.
2. The report binds the given config: the same name, fingerprint and
   mapping.
3. The raw facts of the report derive the same report again, and the
   canonical bytes of the two are equal.
4. The audit passed. Each step passed with exit code 0, and each pinned seal
   is the seal of its step. The probe shows an isolated environment with no
   torch. The setup argv shows a new venv without system site packages and
   a wheel install with no dependencies and no index. Each component ran
   ``{venv}/bin/<command>`` with the arguments of the config, in
   ``{work}``, with only ``{venv}/bin`` on PATH.

A report file must hold the canonical JSON of the report and one newline.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_json_bytes, canonical_sha256, loads_strict
from .kernel_launch_io import read_bounded
from .platform_release_config import AuditConfig
from .platform_release_host import isolated
from .platform_release_io import (
    PlatformReleaseError,
    PlatformReleaseVerificationError,
    require,
)
from .platform_release_report import (
    REPORT,
    REPORT_FIELDS,
    SCHEMA_VERSION,
    build_report,
    facts_of,
)

MAX_REPORT_BYTES = 4 * 1024 * 1024
STEP_ENVIRONMENT = {
    "cwd": "{work}",
    "PATH": "{venv}/bin",
    "HOME": "{output}/home",
    "TMPDIR": "{output}/tmp",
}
VENV_PYTHON = "{venv}/bin/python"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def report_bytes(report: Mapping) -> bytes:
    """The bytes of a report file: canonical JSON and one newline."""

    return canonical_json_bytes(report) + b"\n"


def load_report(path: Path) -> tuple[bytes, dict]:
    """Read one bounded, duplicate-free JSON report; return its bytes and value."""

    try:
        payload = read_bounded(path, limit=MAX_REPORT_BYTES, label="report")
        value = loads_strict(payload, label="report")
    except KernelLaunchError as error:
        raise PlatformReleaseError(str(error)) from error
    require(isinstance(value, dict), "the report must be a JSON object")
    return payload, value


def _reject(message: str) -> None:
    raise PlatformReleaseVerificationError(message)


def _check_seal(report: Mapping) -> None:
    if set(report) != REPORT_FIELDS:
        missing = sorted(REPORT_FIELDS - set(report))
        extra = sorted(set(report) - REPORT_FIELDS)
        _reject(f"report fields mismatch: missing {missing}, extra {extra}")
    seal = report["report_sha256"]
    body = {key: value for key, value in report.items() if key != "report_sha256"}
    try:
        digest = canonical_sha256(body)
    except ValueError:
        digest = None
    if type(seal) is not str or _SHA256.fullmatch(seal) is None or seal != digest:
        _reject("the report seal does not match its content")
    if report["schema_version"] != SCHEMA_VERSION or report["report"] != REPORT:
        _reject(f"the report is not a {REPORT} report of schema_version 1")


def _check_binding(report: Mapping, config: AuditConfig) -> None:
    bound = report["config"]
    expected = {
        "name": config.name,
        "sha256": config.fingerprint(),
        "mapping": config.to_mapping(),
    }
    if bound != expected:
        _reject("the report binds another config than the given config")


def _check_derivation(report: Mapping, config: AuditConfig) -> None:
    try:
        rebuilt = build_report(config, facts_of(report))
    except PlatformReleaseError as error:
        _reject(f"the report facts break the audit contract: {error}")
    if canonical_json_bytes(rebuilt) != canonical_json_bytes(report):
        _reject("the derived fields differ from a new derivation of the facts")


def _steps(report: Mapping) -> dict[str, Mapping]:
    return {item["id"]: item for item in report["steps"]}


def _check_setup_argv(report: Mapping, config: AuditConfig) -> None:
    steps = _steps(report)
    if steps["create-venv"]["argv"][1:] != ["-m", "venv", "{venv}"]:
        _reject("create-venv must make a new venv without system site packages")
    for identifier in (
        "install-wheel",
        "install-numpy",
        "probe-isolation",
        "pip-freeze",
    ):
        if steps[identifier]["argv"][0] != VENV_PYTHON:
            _reject(f"{identifier} must run the python of the new venv")
    wheel = steps["install-wheel"]["argv"]
    if not {"--no-deps", "--no-index"} <= set(wheel) or wheel[-1] != (
        f"{{output}}/dist/{report['wheel']['file']}"
    ):
        _reject("install-wheel must install the built wheel with no deps and no index")
    numpy = steps["install-numpy"]["argv"]
    source = report["numpy_source"]
    if source["kind"] == "find-links":
        if _after(numpy, "--find-links") != "{wheelhouse}" or "--no-index" not in numpy:
            _reject("install-numpy must use only the wheelhouse")
    elif _after(numpy, "--index-url") != source["index_url"] or "--no-index" in numpy:
        _reject("install-numpy must use the index of the config")
    if numpy[-1] != config.numpy.requirement:
        _reject("install-numpy must install the numpy requirement of the config")


def _after(argv: list[str], flag: str) -> str | None:
    """The argument after the first ``flag`` in argv, or None."""

    if flag not in argv[:-1]:
        return None
    return argv[argv.index(flag) + 1]


def _check_components(report: Mapping, config: AuditConfig) -> None:
    for key, value in STEP_ENVIRONMENT.items():
        if report["step_environment"][key] != value:
            _reject(f"the step environment {key} must be {value}")
    steps = _steps(report)
    for step in config.steps:
        if steps[step.id]["argv"] != [f"{{venv}}/bin/{step.command}", *step.args]:
            _reject(
                f"{step.id} must run the installed {step.command} as the config says"
            )


def _check_passed(report: Mapping, config: AuditConfig) -> None:
    for item in report["steps"]:
        if item["status"] != "passed" or item["exit_code"] != 0:
            _reject(f"step {item['id']} did not pass: {item['reason']}")
    steps = _steps(report)
    for identifier, seal in config.pinned_seals.items():
        if steps[identifier]["seal"] != seal:
            _reject(f"step {identifier} does not name its pinned seal")
    environment = report["environment"]
    if environment is None or not isolated(environment):
        _reject("the probe shows no isolated environment")
    if environment["torch_found"] is not False:
        _reject("torch was importable in the new environment")
    if report["summary"]["passed_all"] is not True:
        _reject("the summary does not show that each step passed")


def verify_report(
    report: Mapping, config: AuditConfig, *, payload: bytes | None = None
) -> dict[str, object]:
    """Verify a report against its config; return the facts of its summary line."""

    _check_seal(report)
    _check_binding(report, config)
    _check_derivation(report, config)
    if payload is not None and payload != report_bytes(report):
        _reject("the report file is not canonical JSON and one newline")
    _check_passed(report, config)
    _check_setup_argv(report, config)
    _check_components(report, config)
    summary = report["summary"]
    return {
        "report_sha256": report["report_sha256"],
        "steps": summary["steps"],
        "passed": summary["passed"],
        "pinned_seals": f"{summary['pinned_seals_matched']}/{summary['pinned_seals']}",
        "commit": report["commit"]["commit"],
        "wheel_sha256": report["wheel"]["sha256"],
        "numpy_source": report["numpy_source"]["kind"],
    }


def verified_line(facts: Mapping[str, object]) -> str:
    """The summary line that ``ai-journey-platform verify`` prints."""

    return (
        f"verified_platform_audit={facts['report_sha256']} steps={facts['steps']} "
        f"passed={facts['passed']} pinned_seals={facts['pinned_seals']} "
        f"commit={str(facts['commit'])[:12]} wheel_sha256={facts['wheel_sha256']} "
        f"numpy_source={facts['numpy_source']} isolated=true"
    )
