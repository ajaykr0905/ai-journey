"""The independent verifier of a sealed Day 90 audit report.

``verify_report`` trusts no derived field of the report. It runs these
checks in order:

1. The report holds exactly the report fields, and ``report_sha256`` seals
   the canonical JSON of the other fields.
2. The report binds the given config: the same name, fingerprint and
   mapping.
3. The raw facts of the report derive the same report again, and the
   canonical bytes of the two are equal.
4. Each step ran in the order of the audit and passed with exit code 0.
5. The code of this module reads each last stdout line again. It uses no
   check of ``platform_release_report`` or ``platform_release_host``. So one
   fault in those checks cannot let a bad report pass both the audit and
   this verifier:

   * each component line names the seal of its step record, each pinned
     seal and each seal of ``same_seal_as``, and holds each field of the
     config with the same JSON type and value;
   * the probe line is the environment field. It shows a separate prefix
     that loads its own ``ai_journey`` and numpy, no user site, no import
     path in the repository or in other site-packages, and no torch;
   * the pip freeze names the built wheel once, with its SHA-256, and the
     numpy of the probe. It names no torch, and its last line is the last
     line of the ``pip-freeze`` step;
   * the summary holds each count of a passed audit;
   * the status, reason and seal of each step, the environment and the
     summary have the same canonical bytes as the values that this module
     derives.

6. The setup argv shows a new venv without system site packages and a
   wheel install with no dependencies and no index. Each component ran
   ``{venv}/bin/<command>`` with the arguments of the config, in
   ``{work}``, with only ``{venv}/bin`` on PATH.

A report file must hold the canonical JSON of the report and one newline.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_json_bytes, canonical_sha256, loads_strict
from .kernel_launch_io import read_bounded
from .platform_release_config import SETUP_STEPS, AuditConfig
from .platform_release_io import (
    PlatformReleaseError,
    PlatformReleaseVerificationError,
    require,
)
from .platform_release_report import (
    PROJECT,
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
# The first token of the form key=<64 hex digits>, with a key of one or more
# characters that are not space or "=".
_SEAL_TOKEN = re.compile(r"(?:^|\s)[^\s=]+=([0-9a-f]{64})(?=\s|$)")
# The probe flags of a separate prefix that loads its own packages, as this
# module reads them.
_PROBE_TRUE = (
    "prefix_differs_from_base_prefix",
    "executable_in_prefix",
    "ai_journey_in_prefix",
    "numpy_in_prefix",
)
_PROBE_FALSE = ("user_site_enabled", "torch_found")
_PROBE_ZERO = ("path_entries_in_repository", "path_entries_in_other_site_packages")
_PACKAGE_FILE = re.compile(r"lib/python3\.[0-9]+/site-packages/ai_journey/__init__\.py")
_TORCH = re.compile(r"torch(?:==|\s+@\s)", re.IGNORECASE)
_MISSING = object()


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


def _check_steps(report: Mapping, config: AuditConfig) -> None:
    order = [*SETUP_STEPS, *(step.id for step in config.steps)]
    if [item["id"] for item in report["steps"]] != order:
        _reject("the steps are not the steps of the audit in their order")
    for item in report["steps"]:
        if (
            item["status"] != "passed"
            or item["ran"] is not True
            or item["exit_code"] != 0
            or item["error"] is not None
            or item["reason"] is not None
        ):
            _reject(f"step {item['id']} did not pass: {item['reason']}")


def _json_object(line: object) -> dict | None:
    """The JSON object of a line, or None for any other line."""

    if type(line) is not str:
        return None
    try:
        value = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return value if type(value) is dict else None


def _named_seal(line: object) -> str | None:
    """The seal that a line names: its JSON report_sha256 or its first seal token."""

    if type(line) is not str:
        return None
    value = _json_object(line)
    if value is not None:
        seal = value.get("report_sha256")
        return seal if type(seal) is str and _SHA256.fullmatch(seal) else None
    match = _SEAL_TOKEN.search(line)
    return None if match is None else match[1]


def _dotted(value: object, key: str) -> object:
    for part in key.split("."):
        if type(value) is not dict or part not in value:
            return _MISSING
        value = value[part]
    return value


def _check_lines(report: Mapping, config: AuditConfig) -> dict[str, str | None]:
    """Check each last line with the code of this module; return the seals."""

    steps = _steps(report)
    for identifier in SETUP_STEPS:
        if steps[identifier]["seal"] is not None:
            _reject(f"setup step {identifier} names a seal")
    named: dict[str, str | None] = {}
    for step in config.steps:
        line = steps[step.id]["last_stdout_line"]
        seal = named[step.id] = _named_seal(line)
        if steps[step.id]["seal"] != seal:
            _reject(f"step {step.id} records another seal than its last line names")
        if step.seal is not None and seal != step.seal:
            _reject(f"step {step.id} does not print its pinned seal")
        if step.fields is not None:
            value = _json_object(line)
            if value is None:
                _reject(f"step {step.id} printed no JSON object")
            for key, expected in step.fields:
                actual = _dotted(value, key)
                if (
                    actual is _MISSING
                    or type(actual) is not type(expected)
                    or actual != expected
                ):
                    _reject(f"step {step.id} field {key} is not {json.dumps(expected)}")
        if step.same_seal_as is not None and (
            seal is None or seal != named[step.same_seal_as]
        ):
            _reject(f"step {step.id} does not print the seal of {step.same_seal_as}")
    return named


def _check_probe(report: Mapping) -> dict:
    probe = _json_object(_steps(report)["probe-isolation"]["last_stdout_line"])
    if probe is None:
        _reject("the isolation probe printed no JSON object")
    if canonical_json_bytes(report["environment"]) != canonical_json_bytes(probe):
        _reject("the environment field is not the line of the isolation probe")
    for key in _PROBE_TRUE:
        if probe.get(key) is not True:
            _reject(f"the probe shows no isolated environment: {key} is not true")
    for key in _PROBE_FALSE:
        if probe.get(key) is not False:
            _reject(f"the probe shows no isolated environment: {key} is not false")
    for key in _PROBE_ZERO:
        if type(probe.get(key)) is not int or probe.get(key) != 0:
            _reject(f"the probe shows no isolated environment: {key} is not 0")
    package = probe.get("ai_journey_file")
    if type(package) is not str or _PACKAGE_FILE.fullmatch(package) is None:
        _reject("ai_journey did not load from the site-packages of the new venv")
    if type(probe.get("numpy_version")) is not str:
        _reject("the probe names no numpy version")
    return probe


def _check_freeze(report: Mapping, probe: Mapping) -> None:
    wheel = report["wheel"]
    if type(wheel) is not dict:
        _reject("the report names no built wheel")
    freeze = report["pip_freeze"]
    url = f"file://{{output}}/dist/{wheel['file']}#sha256={wheel['sha256']}"
    if freeze.count(f"{PROJECT} @ {url}") != 1:
        _reject("the pip freeze does not name the built wheel once")
    if f"numpy=={probe['numpy_version']}" not in freeze:
        _reject("the pip freeze does not name the numpy that the probe loaded")
    if any(_TORCH.match(item) for item in freeze):
        _reject("the pip freeze names torch")
    if freeze[-1] != _steps(report)["pip-freeze"]["last_stdout_line"]:
        _reject("the pip freeze is not the output of the pip-freeze step")


def _passed_summary(config: AuditConfig) -> dict:
    steps = len(SETUP_STEPS) + len(config.steps)
    pinned = len(config.pinned_seals)
    return {
        "steps": steps,
        "passed": steps,
        "failed": 0,
        "skipped": 0,
        "pinned_seals": pinned,
        "pinned_seals_matched": pinned,
        "isolated": True,
        "torch_found": False,
        "passed_all": True,
    }


def _check_summary(report: Mapping, config: AuditConfig) -> None:
    if canonical_json_bytes(report["summary"]) != canonical_json_bytes(
        _passed_summary(config)
    ):
        _reject("the summary does not show that each step passed")


def _check_own_derivation(
    report: Mapping,
    config: AuditConfig,
    seals: Mapping[str, str | None],
    probe: Mapping,
) -> None:
    """Derive each derived field again with this module and compare the bytes."""

    order = [*SETUP_STEPS, *(step.id for step in config.steps)]
    found = {
        "steps": [
            [item["id"], item["status"], item["reason"], item["seal"]]
            for item in report["steps"]
        ],
        "environment": report["environment"],
        "summary": report["summary"],
    }
    own = {
        "steps": [[name, "passed", None, seals.get(name)] for name in order],
        "environment": probe,
        "summary": _passed_summary(config),
    }
    if canonical_json_bytes(found) != canonical_json_bytes(own):
        _reject("the derived fields differ from the derivation of this verifier")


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


def verify_report(
    report: Mapping, config: AuditConfig, *, payload: bytes | None = None
) -> dict[str, object]:
    """Verify a report against its config; return the facts of its summary line."""

    _check_seal(report)
    _check_binding(report, config)
    _check_derivation(report, config)
    if payload is not None and payload != report_bytes(report):
        _reject("the report file is not canonical JSON and one newline")
    _check_steps(report, config)
    seals = _check_lines(report, config)
    probe = _check_probe(report)
    _check_freeze(report, probe)
    _check_summary(report, config)
    _check_own_derivation(report, config, seals, probe)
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
