"""The sealed report of one Day 90 clean-environment audit.

The audit runner records raw facts only: the commit, the host, the wheel,
the numpy source, the pip freeze, the clock, and for each step its argv,
exit code, error, elapsed time and last output lines. ``build_report``
derives the rest from those facts and the config:

* the status of each step: ``passed``, ``failed`` or ``skipped``, with a
  reason, and the seal that its last stdout line names;
* the probe of the new environment, read again from the last line of the
  ``probe-isolation`` step;
* the summary and the evidence boundary.

A step runs only when each step that it depends on passed. A setup step
depends on each earlier setup step. A component step depends on each setup
step and on the steps that its ``after`` names. ``blocking_step`` gives
that rule to the runner, and the derivation refuses facts that break it.
So a verifier can rebuild each derived field from the facts and compare
the canonical bytes.

Last, ``report_sha256`` seals the canonical JSON of all other fields.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

from .kernel_launch_io import canonical_sha256
from .platform_release_config import SETUP_STEPS, AuditConfig, Step
from .platform_release_host import isolated, parse_probe
from .platform_release_io import PlatformReleaseError, fields, require, text

SCHEMA_VERSION = 1
REPORT = "day-90-platform-audit"
PROJECT = "ajay-ai-journey"
STATUSES = ("passed", "failed", "skipped")
MAX_LINE = 16 * 1024
MAX_FREEZE_LINES = 256
MAX_ARGV = 64
EVIDENCE_BOUNDARY = (
    "One host ran this audit on one commit, with CPU code paths only. The new "
    "environment held the wheel, numpy and the pip tools, and no torch. The "
    "audit verified the recorded measured reports again, but it did not measure "
    "them again."
)
REPORT_FIELDS = {
    "schema_version",
    "report",
    "config",
    "commit",
    "host",
    "audit_python",
    "environment",
    "wheel",
    "numpy_source",
    "pip_freeze",
    "step_environment",
    "started_utc",
    "finished_utc",
    "load_average_before",
    "load_average_after",
    "steps",
    "summary",
    "evidence_boundary",
    "report_sha256",
}
FACT_FIELDS = (
    "commit",
    "host",
    "audit_python",
    "wheel",
    "numpy_source",
    "pip_freeze",
    "step_environment",
    "started_utc",
    "finished_utc",
    "load_average_before",
    "load_average_after",
    "steps",
)
STEP_FACT_FIELDS = (
    "id",
    "kind",
    "component",
    "argv",
    "ran",
    "exit_code",
    "error",
    "elapsed_seconds",
    "last_stdout_line",
    "last_stderr_line",
)
STEP_FIELDS = (*STEP_FACT_FIELDS, "status", "reason", "seal")
CPU_SOURCES = (None, "sysctl machdep.cpu.brand_string", "/proc/cpuinfo model name")
MEMORY_SOURCES = (None, "sysctl hw.memsize", "/proc/meminfo MemTotal")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_OBJECT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}[A-Za-z0-9.+]*")
_WHEEL = re.compile(r"[A-Za-z0-9_]+-[0-9][A-Za-z0-9_.+]*-py3-none-any\.whl")
_NUMPY_WHEEL = re.compile(r"numpy-[0-9][A-Za-z0-9_.+-]*\.whl")
_VARIABLE = re.compile(r"[A-Z][A-Z0-9_]{0,63}")


def _optional_text(value: object, name: str, limit: int) -> None:
    if value is not None:
        text(value, name, limit)


def _line(value: object, name: str) -> None:
    require(
        value is None
        or (
            type(value) is str
            and 0 < len(value) <= MAX_LINE
            and value == value.strip()
            and "\n" not in value
            and "\r" not in value
        ),
        f"{name} must be one stripped line of at most {MAX_LINE} characters or null",
    )


def _count(value: object, name: str, *, positive: bool = False) -> None:
    require(
        type(value) is int and value >= (1 if positive else 0),
        f"{name} must be a {'positive' if positive else 'non-negative'} integer",
    )


def _seconds(value: object, name: str) -> None:
    require(
        type(value) in (int, float) and value >= 0,
        f"{name} must be a non-negative number",
    )


def _commit(value: object) -> dict:
    commit = dict(
        fields(
            value, {"commit", "tree", "commit_time", "dirty", "dirty_entries"}, "commit"
        )
    )
    for key in ("commit", "tree"):
        require(
            type(commit[key]) is str and _OBJECT_ID.fullmatch(commit[key]) is not None,
            f"commit {key} must be a git object id",
        )
    _count(commit["commit_time"], "commit commit_time")
    _count(commit["dirty_entries"], "commit dirty_entries")
    require(
        type(commit["dirty"]) is bool
        and commit["dirty"] is (commit["dirty_entries"] > 0),
        "commit dirty must be true when dirty_entries is above 0",
    )
    return commit


def _host(value: object) -> dict:
    host = dict(
        fields(
            value,
            {
                "system",
                "release",
                "platform",
                "machine",
                "cpu_count",
                "cpu_model",
                "cpu_model_source",
                "memory_bytes",
                "memory_source",
            },
            "host",
        )
    )
    text(host["system"], "host system", 64)
    text(host["release"], "host release", 128)
    text(host["platform"], "host platform", 200)
    text(host["machine"], "host machine", 64)
    if host["cpu_count"] is not None:
        _count(host["cpu_count"], "host cpu_count", positive=True)
    _optional_text(host["cpu_model"], "host cpu_model", 200)
    if host["memory_bytes"] is not None:
        _count(host["memory_bytes"], "host memory_bytes", positive=True)
    require(
        host["cpu_model_source"] in CPU_SOURCES
        and (host["cpu_model"] is None) is (host["cpu_model_source"] is None),
        "host cpu_model_source must name the source of cpu_model",
    )
    require(
        host["memory_source"] in MEMORY_SOURCES
        and (host["memory_bytes"] is None) is (host["memory_source"] is None),
        "host memory_source must name the source of memory_bytes",
    )
    return host


def _audit_python(value: object) -> dict:
    python = dict(
        fields(
            value,
            {
                "version",
                "implementation",
                "in_virtual_environment",
                "build_version",
                "setuptools_version",
            },
            "audit_python",
        )
    )
    for key in ("version", "build_version", "setuptools_version"):
        require(
            type(python[key]) is str and _VERSION.fullmatch(python[key]) is not None,
            f"audit_python {key} must be a version",
        )
    text(python["implementation"], "audit_python implementation", 32)
    require(
        type(python["in_virtual_environment"]) is bool,
        "audit_python in_virtual_environment must be a boolean",
    )
    return python


def _file_facts(value: object, label: str, pattern: re.Pattern, extra=()) -> dict:
    facts = dict(fields(value, {"file", "sha256", "bytes", *extra}, label))
    require(
        type(facts["file"]) is str and pattern.fullmatch(facts["file"]) is not None,
        f"{label} file must be a wheel file name",
    )
    require(
        type(facts["sha256"]) is str and _SHA256.fullmatch(facts["sha256"]) is not None,
        f"{label} sha256 must be 64 lowercase hex digits",
    )
    _count(facts["bytes"], f"{label} bytes", positive=True)
    return facts


def _wheel(value: object, commit: Mapping) -> dict | None:
    if value is None:
        return None
    wheel = _file_facts(value, "wheel", _WHEEL, ("source_date_epoch",))
    require(
        wheel["source_date_epoch"] == commit["commit_time"]
        and type(wheel["source_date_epoch"]) is int,
        "wheel source_date_epoch must be the commit time",
    )
    return wheel


def _numpy_source(value: object, config: AuditConfig) -> dict:
    source = dict(
        fields(value, {"kind", "requirement", "index_url", "wheels"}, "numpy_source")
    )
    require(
        source["kind"] in ("find-links", "index"),
        "numpy_source kind must be find-links or index",
    )
    require(
        source["requirement"] == config.numpy.requirement,
        "numpy_source requirement must be the requirement of the config",
    )
    require(type(source["wheels"]) is list, "numpy_source wheels must be a list")
    wheels = [
        _file_facts(item, "numpy_source wheel", _NUMPY_WHEEL)
        for item in source["wheels"]
    ]
    names = [item["file"] for item in wheels]
    require(
        names == sorted(set(names)), "numpy_source wheels must be sorted and distinct"
    )
    if source["kind"] == "find-links":
        require(
            source["index_url"] is None and 0 < len(wheels) <= 16,
            "a find-links source names 1 to 16 numpy wheels and no index",
        )
    else:
        require(
            source["index_url"] == config.numpy.index_url and not wheels,
            "an index source names the index of the config and no wheel",
        )
    source["wheels"] = wheels
    return source


def _pip_freeze(value: object) -> list[str]:
    require(
        type(value) is list and len(value) <= MAX_FREEZE_LINES,
        f"pip_freeze must be a list of at most {MAX_FREEZE_LINES} lines",
    )
    for item in value:
        text(item, "a pip_freeze line", 400)
    return list(value)


def _step_environment(value: object) -> dict:
    environment = dict(
        fields(
            value, {"cwd", "PATH", "HOME", "TMPDIR", "variables"}, "step_environment"
        )
    )
    for key in ("cwd", "PATH", "HOME", "TMPDIR"):
        text(environment[key], f"step_environment {key}", 400)
    names = environment["variables"]
    # The type of each name comes first, so a bad name cannot raise TypeError.
    require(
        type(names) is list
        and all(type(item) is str and _VARIABLE.fullmatch(item) for item in names)
        and names == sorted(set(names))
        and {"PATH", "HOME", "TMPDIR"} <= set(names),
        "step_environment variables must be the sorted variable names",
    )
    environment["variables"] = list(names)
    return environment


def _load_average(value: object, name: str) -> list | None:
    if value is None:
        return None
    require(type(value) is list and len(value) == 3, f"{name} must hold 3 numbers")
    for item in value:
        _seconds(item, name)
    return list(value)


def _step_facts(value: object, expected_id: str, step: Step | None) -> dict:
    facts = dict(fields(value, set(STEP_FACT_FIELDS), f"step {expected_id}"))
    require(facts["id"] == expected_id, f"the next step must be {expected_id}")
    label = f"step {expected_id}"
    if step is None:
        require(
            facts["kind"] == "setup" and facts["component"] is None,
            f"{label} must be a setup step with no component",
        )
    else:
        require(
            facts["kind"] == "component" and facts["component"] == step.component,
            f"{label} must be a component step of {step.component}",
        )
    argv = facts["argv"]
    require(
        type(argv) is list and 0 < len(argv) <= MAX_ARGV,
        f"{label} argv must hold 1 to {MAX_ARGV} arguments",
    )
    for item in argv:
        text(item, f"{label} argument", 4096)
    facts["argv"] = list(argv)
    require(type(facts["ran"]) is bool, f"{label} ran must be a boolean")
    _optional_text(facts["error"], f"{label} error", 400)
    _line(facts["last_stdout_line"], f"{label} last_stdout_line")
    _line(facts["last_stderr_line"], f"{label} last_stderr_line")
    if facts["exit_code"] is not None:
        require(
            type(facts["exit_code"]) is int, f"{label} exit_code must be an integer"
        )
    if not facts["ran"]:
        require(
            all(
                facts[key] is None
                for key in (
                    "exit_code",
                    "error",
                    "elapsed_seconds",
                    "last_stdout_line",
                    "last_stderr_line",
                )
            ),
            f"{label} did not run, so it must hold no result",
        )
    else:
        _seconds(facts["elapsed_seconds"], f"{label} elapsed_seconds")
        require(
            facts["exit_code"] is not None or facts["error"] is not None,
            f"{label} ran, so it needs an exit code or an error",
        )
    return facts


def observed_seal(line: str | None) -> str | None:
    """The seal that a last stdout line names, or None.

    A JSON line names its ``report_sha256``. Another line names the value of
    its first ``key=<64 hex digits>`` token, as the summary line of each
    sealed lab report does.
    """

    if line is None:
        return None
    try:
        value = json.loads(line)
    except (ValueError, RecursionError):
        value = None
    if isinstance(value, dict):
        seal = value.get("report_sha256")
        return seal if type(seal) is str and _SHA256.fullmatch(seal) else None
    for token in line.split():
        key, equals, rest = token.partition("=")
        if key and equals and _SHA256.fullmatch(rest):
            return rest
    return None


def _field(value: object, key: str) -> tuple[bool, object]:
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return False, None
        value = value[part]
    return True, value


def _component_problem(
    step: Step, line: str | None, seals: Mapping[str, str | None]
) -> str | None:
    seal = observed_seal(line)
    if step.seal is not None and seal != step.seal:
        return "the last line does not name the pinned seal"
    if step.fields is not None:
        try:
            value = json.loads(line or "")
        except (ValueError, RecursionError):
            value = None
        if not isinstance(value, dict):
            return "the last line is not a JSON object"
        for key, expected in step.fields:
            found, actual = _field(value, key)
            if not found:
                return f"the last line has no field {key}"
            if type(actual) is not type(expected) or actual != expected:
                shown = json.dumps(actual, sort_keys=True)[:80]
                return f"field {key} is {shown}, not {json.dumps(expected)}"
    if step.same_seal_as is not None and (
        seal is None or seal != seals[step.same_seal_as]
    ):
        return f"the seal is not the seal of {step.same_seal_as}"
    return None


def _freeze_problem(freeze: Sequence[str], wheel: Mapping | None, probe) -> str | None:
    if wheel is None:
        return "no wheel was built"
    tail = f"/{wheel['file']}#sha256={wheel['sha256']}"
    if not any(
        item.startswith(f"{PROJECT} @ file://") and item.endswith(tail)
        for item in freeze
    ):
        return f"the freeze does not name the built wheel of {PROJECT}"
    if probe is not None and f"numpy=={probe['numpy_version']}" not in freeze:
        return "the freeze does not name the numpy that the probe loaded"
    return None


def _probe_of(facts: Mapping) -> dict | None:
    if not facts["ran"] or facts["exit_code"] != 0 or facts["error"] is not None:
        return None
    try:
        return parse_probe(facts["last_stdout_line"])
    except PlatformReleaseError:
        return None


def _setup_problem(
    facts: Mapping, wheel: Mapping | None, probe, freeze: Sequence[str]
) -> str | None:
    if facts["id"] == "build-wheel" and wheel is None:
        return "the build wrote no single wheel"
    if facts["id"] == "probe-isolation":
        if probe is None:
            return "the probe printed no valid JSON line"
        if not isolated(probe):
            return "the probe shows no isolated environment"
        if probe["torch_found"]:
            return "torch is importable in the new environment"
    if facts["id"] == "pip-freeze":
        return _freeze_problem(freeze, wheel, probe)
    return None


def blocking_step(
    identifier: str, config: AuditConfig, statuses: Mapping[str, str]
) -> str | None:
    """The first step that must pass before ``identifier`` runs and did not."""

    if identifier in SETUP_STEPS:
        needed = SETUP_STEPS[: SETUP_STEPS.index(identifier)]
    else:
        needed = (*SETUP_STEPS, *config.step(identifier).after)
    for item in needed:
        if statuses.get(item) != "passed":
            return item
    return None


def derive_steps(
    config: AuditConfig,
    steps: Sequence[object],
    *,
    wheel: Mapping | None,
    pip_freeze: Sequence[str],
) -> tuple[list[dict], dict | None]:
    """Derive the status, reason and seal of each step, in the audit order.

    ``steps`` may hold only the first steps, as while the runner works.
    """

    order = [*SETUP_STEPS, *(item.id for item in config.steps)]
    require(
        type(steps) in (list, tuple) and len(steps) <= len(order),
        f"steps must hold at most the {len(order)} audit steps",
    )
    records: list[dict] = []
    statuses: dict[str, str] = {}
    seals: dict[str, str | None] = {}
    probe = None
    for index, value in enumerate(steps):
        identifier = order[index]
        step = None if identifier in SETUP_STEPS else config.step(identifier)
        facts = _step_facts(value, identifier, step)
        blocker = blocking_step(identifier, config, statuses)
        if not facts["ran"]:
            require(
                blocker is not None,
                f"step {identifier} did not run, but each step before it passed",
            )
            status, reason = "skipped", f"{blocker} did not pass"
        else:
            require(blocker is None, f"step {identifier} ran after {blocker} failed")
            if identifier == "probe-isolation":
                probe = _probe_of(facts)
            if facts["error"] is not None:
                problem = facts["error"]
            elif facts["exit_code"] != 0:
                problem = f"exit code {facts['exit_code']}"
            elif step is None:
                problem = _setup_problem(facts, wheel, probe, pip_freeze)
            else:
                problem = _component_problem(step, facts["last_stdout_line"], seals)
            status, reason = ("failed", problem) if problem else ("passed", None)
        seal = None if step is None else observed_seal(facts["last_stdout_line"])
        statuses[identifier] = status
        seals[identifier] = seal
        records.append({**facts, "status": status, "reason": reason, "seal": seal})
    return records, probe


def _summary(config: AuditConfig, steps: Sequence[Mapping], probe) -> dict:
    counts = {
        status: sum(item["status"] == status for item in steps) for status in STATUSES
    }
    pinned = config.pinned_seals
    matched = sum(
        item["status"] == "passed" and item["seal"] == pinned[item["id"]]
        for item in steps
        if item["id"] in pinned
    )
    return {
        "steps": len(steps),
        **counts,
        "pinned_seals": len(pinned),
        "pinned_seals_matched": matched,
        "isolated": probe is not None and isolated(probe),
        "torch_found": None if probe is None else probe["torch_found"],
        "passed_all": counts["failed"] == 0 and counts["skipped"] == 0,
    }


def build_report(config: AuditConfig, facts: Mapping) -> dict:
    """Check the raw facts of one audit, derive the rest and seal the report."""

    raw = fields(facts, set(FACT_FIELDS), "audit facts")
    commit = _commit(raw["commit"])
    wheel = _wheel(raw["wheel"], commit)
    freeze = _pip_freeze(raw["pip_freeze"])
    for key in ("started_utc", "finished_utc"):
        require(
            type(raw[key]) is str and _UTC.fullmatch(raw[key]) is not None,
            f"{key} must be a UTC time such as 2026-12-07T05:20:03Z",
        )
    require(
        raw["started_utc"] <= raw["finished_utc"],
        "finished_utc must not come before started_utc",
    )
    require(
        type(raw["steps"]) is list
        and len(raw["steps"]) == len(SETUP_STEPS) + len(config.steps),
        "steps must hold each setup step and each config step once",
    )
    steps, probe = derive_steps(config, raw["steps"], wheel=wheel, pip_freeze=freeze)
    report = {
        "schema_version": SCHEMA_VERSION,
        "report": REPORT,
        "config": {
            "name": config.name,
            "sha256": config.fingerprint(),
            "mapping": config.to_mapping(),
        },
        "commit": commit,
        "host": _host(raw["host"]),
        "audit_python": _audit_python(raw["audit_python"]),
        "environment": probe,
        "wheel": wheel,
        "numpy_source": _numpy_source(raw["numpy_source"], config),
        "pip_freeze": freeze,
        "step_environment": _step_environment(raw["step_environment"]),
        "started_utc": raw["started_utc"],
        "finished_utc": raw["finished_utc"],
        "load_average_before": _load_average(
            raw["load_average_before"], "load_average_before"
        ),
        "load_average_after": _load_average(
            raw["load_average_after"], "load_average_after"
        ),
        "steps": steps,
        "summary": _summary(config, steps, probe),
        "evidence_boundary": EVIDENCE_BOUNDARY,
    }
    try:
        report["report_sha256"] = canonical_sha256(report)
    except ValueError as error:
        raise PlatformReleaseError(
            f"the report is not canonical JSON: {error}"
        ) from error
    return report


def facts_of(report: Mapping) -> dict:
    """Return the raw facts of a report, so a verifier can derive it again."""

    raw = {key: report[key] for key in FACT_FIELDS if key != "steps"}
    steps = report["steps"]
    require(type(steps) is list, "steps must be a list")
    raw["steps"] = [
        {key: item[key] for key in STEP_FACT_FIELDS}
        if isinstance(item, dict) and set(item) == set(STEP_FIELDS)
        else item
        for item in steps
    ]
    return raw
