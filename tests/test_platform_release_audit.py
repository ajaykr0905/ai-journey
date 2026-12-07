"""Tests of the Day 90 audit runner with real git and a fake process host.

The fake host plays the build, the venv, pip, the probe and each installed
command. Git and the unpack of the source archive are real. So these tests
cover the order, the skips, the environment and the redaction of an audit
in less than a second per run. ``test_platform_release_recorded`` pins one
real audit of this checkout.
"""

import hashlib
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from ai_journey import platform_release_audit
from ai_journey.platform_release_audit import (
    STEP_TIMEOUT_SECONDS,
    Completed,
    last_line,
    run_audit,
    run_process,
)
from ai_journey.platform_release_config import SETUP_STEPS
from ai_journey.platform_release_host import Redactor, git_facts
from ai_journey.platform_release_io import (
    PlatformReleaseError,
    PlatformReleaseUnavailableError,
    PlatformReleaseVerificationError,
)
from ai_journey.platform_release_report import MAX_LINE
from ai_journey.platform_release_verify import verify_report
from test_platform_release_gates import git
from test_platform_release_host import ISOLATED, commit_all
from test_platform_release_report import CONFIG, component_line

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is missing")
NUMPY_WHEEL = "numpy-1.26.4-cp311-cp311-macosx_11_0_arm64.whl"
WHEEL = "ajay_ai_journey-0.1.0-py3-none-any.whl"


class FakeHost:
    """Play each process of an audit except git, and record each call."""

    def __init__(self, *, codes=None, results=None, missing=()):
        self.calls = []
        self.codes = codes or {}
        self.results = results or {}
        self.missing = set(missing)
        self.seals = {}

    def step_of(self, argv, work):
        roots = {"source": work.parent / "source", "work": work}
        for step in CONFIG.steps:
            if argv[1:] == step.argv(roots) and Path(argv[0]).name == step.command:
                return step
        raise AssertionError(f"no step runs {argv}")

    def __call__(self, argv, cwd, environment, timeout):
        argv = [str(item) for item in argv]
        if Path(argv[0]).name == "git":
            return run_process(argv, cwd, environment, timeout)
        self.calls.append((argv, cwd, dict(environment), timeout))
        output = cwd.parent
        if argv[1:3] == ["-m", "build"]:
            dist = Path(argv[argv.index("--outdir") + 1])
            dist.mkdir(parents=True, exist_ok=True)
            (dist / WHEEL).write_bytes(b"wheel of the exported commit")
            return self.result("build-wheel", b"Successfully built wheel\n")
        if argv[1:3] == ["-m", "venv"]:
            scripts = Path(argv[3]) / "bin"
            scripts.mkdir(parents=True)
            names = {"python", *(step.command for step in CONFIG.steps)}
            for name in names - self.missing:
                (scripts / name).write_text("#!/bin/sh\n", encoding="utf-8")
                (scripts / name).chmod(0o755)
            return self.result("create-venv", b"")
        if argv[1:4] == ["-m", "pip", "install"]:
            name = "install-wheel" if "--no-deps" in argv else "install-numpy"
            return self.result(name, b"Successfully installed\n")
        if argv[1].endswith("isolation_probe.py"):
            return self.result("probe-isolation", json.dumps(ISOLATED).encode())
        if argv[1:4] == ["-m", "pip", "freeze"]:
            wheel = output / "dist" / WHEEL
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            lines = [
                f"ajay-ai-journey @ file://{os.path.realpath(wheel)}#sha256={digest}",
                "numpy==1.26.4",
                "pip==24.0",
            ]
            return self.result("pip-freeze", "\n".join(lines).encode())
        step = self.step_of(argv, cwd)
        return self.result(step.id, component_line(step, self.seals).encode())

    def result(self, identifier, stdout):
        if identifier in self.results:
            return self.results[identifier]
        return Completed(self.codes.get(identifier, 0), stdout + b"\n", b"note\n")

    def ran(self):
        found = []
        for argv, cwd, _, _ in self.calls:
            if argv[1:3] == ["-m", "build"]:
                found.append("build-wheel")
            elif argv[1:3] == ["-m", "venv"]:
                found.append("create-venv")
            elif argv[1:4] == ["-m", "pip", "install"]:
                found.append(
                    "install-wheel" if "--no-deps" in argv else "install-numpy"
                )
            elif argv[1].endswith("isolation_probe.py"):
                found.append("probe-isolation")
            elif argv[1:4] == ["-m", "pip", "freeze"]:
                found.append("pip-freeze")
            else:
                found.append(self.step_of(argv, cwd).id)
        return found


def repository(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (root / "config").mkdir()
    (root / "config/plan.json").write_text("{}\n", encoding="utf-8")
    commit_all(root)
    (root / "local-note.txt").write_text("not committed\n", encoding="utf-8")
    return root


def wheelhouse(tmp_path):
    directory = tmp_path / "wheelhouse"
    directory.mkdir()
    (directory / NUMPY_WHEEL).write_bytes(b"numpy wheel")
    (directory / "README.txt").write_text("not a wheel\n", encoding="utf-8")
    return directory


def audit(tmp_path, host, *, find_links=True, **keywords):
    root = repository(tmp_path)
    return run_audit(
        CONFIG,
        tmp_path / "out",
        root=root,
        find_links=wheelhouse(tmp_path) if find_links else None,
        runner=host,
        clock=lambda: 1796620803.0,
        monotonic=itertools.count(0, 0.25).__next__,
        load_reader=lambda: (1.0, 2.0, 3.0),
        **keywords,
    )


def by_id(report):
    return {item["id"]: item for item in report["steps"]}


ORDER = [*SETUP_STEPS, *(step.id for step in CONFIG.steps)]


@needs_git
def test_a_fake_audit_runs_each_step_in_order_and_verifies(tmp_path):
    host = FakeHost()
    seen = []

    report = audit(tmp_path, host, on_step=seen.append)

    assert [item["id"] for item in report["steps"]] == ORDER
    assert [item["status"] for item in seen] == ["passed"] * 29
    assert host.ran() == ORDER[1:]
    assert verify_report(report, CONFIG)["steps"] == 29
    assert report["commit"] == git_facts(tmp_path / "repo")
    assert report["commit"]["dirty"] is True
    assert report["wheel"]["file"] == WHEEL
    assert report["wheel"]["source_date_epoch"] == report["commit"]["commit_time"]
    assert report["numpy_source"]["wheels"] == [
        {
            "file": NUMPY_WHEEL,
            "sha256": hashlib.sha256(b"numpy wheel").hexdigest(),
            "bytes": 11,
        }
    ]
    assert (report["started_utc"], report["finished_utc"]) == (
        "2026-12-07T05:20:03Z",
        "2026-12-07T05:20:03Z",
    )
    assert report["load_average_before"] == [1.0, 2.0, 3.0]
    assert {item["elapsed_seconds"] for item in report["steps"]} == {0.25}


@needs_git
def test_the_source_is_the_commit_and_not_the_working_tree(tmp_path):
    audit(tmp_path, FakeHost())
    source = tmp_path / "out/source"

    assert (source / "config/plan.json").read_text(encoding="utf-8") == "{}\n"
    assert not (source / "local-note.txt").exists()
    assert not (source / ".git").exists()


@needs_git
def test_each_step_has_a_fixed_environment_and_its_logs(tmp_path):
    host = FakeHost()
    report = audit(tmp_path, host)
    out = tmp_path / "out"

    build, venv = host.calls[0], host.calls[1]
    assert build[2]["SOURCE_DATE_EPOCH"] == str(report["commit"]["commit_time"])
    assert "SOURCE_DATE_EPOCH" not in venv[2]
    for argv, cwd, environment, timeout in host.calls[2:]:
        assert environment == {
            "PATH": str(out / "venv/bin"),
            "HOME": str(out / "home"),
            "TMPDIR": str(out / "tmp"),
            "PIP_CONFIG_FILE": os.devnull,
            "PYTHONUTF8": "1",
        }
        assert cwd == out / "work"
    assert host.calls[-1][3] == STEP_TIMEOUT_SECONDS
    assert len(list((out / "logs").iterdir())) == 2 * 29
    assert (out / "logs/28-telemetry-dashboard-verify.stderr").read_bytes() == b"note\n"
    assert report["step_environment"]["variables"] == [
        "HOME",
        "PATH",
        "PIP_CONFIG_FILE",
        "PYTHONUTF8",
        "TMPDIR",
    ]


@needs_git
def test_no_root_path_of_the_host_reaches_the_report(tmp_path):
    report = audit(tmp_path, FakeHost())
    data = json.dumps(report)

    for root in (tmp_path, Path(os.path.realpath(tmp_path)), Path.home()):
        assert str(root) not in data
    steps = by_id(report)
    assert steps["install-wheel"]["argv"][-1] == f"{{output}}/dist/{WHEEL}"
    assert steps["install-numpy"]["argv"][-4:] == [
        "--no-index",
        "--find-links",
        "{wheelhouse}",
        "numpy>=1.24,<2",
    ]
    assert steps["probe-isolation"]["argv"][:3] == [
        "{venv}/bin/python",
        "{output}/isolation_probe.py",
        "{repository}",
    ]
    assert steps["serving-recovery-run"]["argv"] == [
        "{venv}/bin/ai-journey-serving-recovery",
        *CONFIG.step("serving-recovery-run").args,
    ]
    assert report["pip_freeze"][0].startswith(
        f"ajay-ai-journey @ file://{{output}}/dist/{WHEEL}#sha256="
    )


@needs_git
def test_a_failed_component_skips_its_dependents_without_running_them(tmp_path):
    host = FakeHost(codes={"serving-recovery-run": 3})

    report = audit(tmp_path, host)
    steps = by_id(report)

    skipped = [item for item in ORDER if steps[item]["status"] == "skipped"]
    assert skipped == [
        "serving-recovery-verify",
        "telemetry-metrics-export",
        "telemetry-metrics-verify",
        "telemetry-traces-export",
        "telemetry-traces-verify",
    ]
    assert not set(skipped) & set(host.ran())
    assert steps["serving-recovery-run"]["reason"] == "exit code 3"
    assert "worker-recovery-verify" in host.ran()
    with pytest.raises(PlatformReleaseVerificationError, match="did not pass"):
        verify_report(report, CONFIG)


@needs_git
def test_a_failed_setup_step_stops_each_later_step(tmp_path):
    host = FakeHost(codes={"build-wheel": 1})

    report = audit(tmp_path, host)

    assert host.ran() == ["build-wheel"]
    assert report["summary"]["skipped"] == 27
    assert report["wheel"] is None
    assert by_id(report)["install-wheel"]["argv"][-1] == "{output}/dist/no-wheel.whl"


@needs_git
def test_a_timeout_keeps_its_partial_output(tmp_path):
    late = Completed(None, b"started\npartial\n", b"", "did not finish in 600 s")
    host = FakeHost(results={"radix-cache-schedule": late})

    step = by_id(audit(tmp_path, host))["radix-cache-schedule"]

    assert (step["status"], step["reason"]) == ("failed", "did not finish in 600 s")
    assert step["exit_code"] is None
    assert step["last_stdout_line"] == "partial"


@needs_git
def test_a_missing_console_script_fails_its_step_without_a_call(tmp_path):
    host = FakeHost(missing={"ai-journey-spec-theory"})

    report = audit(tmp_path, host)
    steps = by_id(report)

    assert steps["spec-theory-cost"]["reason"] == (
        "ai-journey-spec-theory is not an installed console script"
    )
    assert steps["spec-theory-verify"]["status"] == "skipped"
    assert "spec-theory-cost" not in host.ran()


@needs_git
def test_an_audit_with_no_wheelhouse_uses_the_index_of_the_config(tmp_path):
    report = audit(tmp_path, FakeHost(), find_links=False)

    assert report["numpy_source"] == {
        "kind": "index",
        "requirement": "numpy>=1.24,<2",
        "index_url": "https://pypi.org/simple",
        "wheels": [],
    }
    assert by_id(report)["install-numpy"]["argv"][-3:] == [
        "--index-url",
        "https://pypi.org/simple",
        "numpy>=1.24,<2",
    ]
    assert verify_report(report, CONFIG)["numpy_source"] == "index"


@needs_git
def test_a_bad_output_or_wheelhouse_is_refused_before_any_write(tmp_path):
    root = repository(tmp_path)
    host = FakeHost()

    def attempt(output, find_links=None):
        return run_audit(CONFIG, output, root=root, find_links=find_links, runner=host)

    full = tmp_path / "full"
    full.mkdir()
    (full / "x").write_text("x", encoding="utf-8")
    with pytest.raises(PlatformReleaseError, match="new or empty"):
        attempt(full)
    with pytest.raises(PlatformReleaseError, match="outside the repository"):
        attempt(root / "audit")
    with pytest.raises(PlatformReleaseError, match="letters, digits"):
        attempt(tmp_path / "with space")
    link = tmp_path / "link"
    link.symlink_to(full)
    with pytest.raises(PlatformReleaseError, match="symlink"):
        attempt(link)
    empty = tmp_path / "empty-wheelhouse"
    empty.mkdir()
    with pytest.raises(PlatformReleaseError, match="1 to 16 numpy wheels"):
        attempt(tmp_path / "out", empty)
    with pytest.raises(PlatformReleaseError, match="must be a directory"):
        attempt(tmp_path / "out", tmp_path / "missing")
    with pytest.raises(PlatformReleaseUnavailableError, match="not a git work tree"):
        run_audit(CONFIG, tmp_path / "out", root=tmp_path / "full", runner=host)
    assert not (tmp_path / "out").exists()
    assert host.calls == []


@needs_git
@pytest.mark.parametrize("package", ("build", "setuptools"))
def test_a_python_without_a_build_tool_is_unavailable(tmp_path, monkeypatch, package):
    real = platform_release_audit.metadata.version

    def version(name):
        if name == package:
            raise platform_release_audit.metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(platform_release_audit.metadata, "version", version)

    with pytest.raises(PlatformReleaseUnavailableError, match=f"the {package} package"):
        audit(tmp_path, FakeHost())
    assert not (tmp_path / "out").exists()


def test_run_process_returns_the_exit_code_and_both_outputs(tmp_path):
    code = "import sys; print('one'); print('two'); print('err', file=sys.stderr)"

    result = run_process(
        [sys.executable, "-c", code + "; sys.exit(4)"], tmp_path, dict(os.environ), 60
    )

    assert result == Completed(4, b"one\ntwo\n", b"err\n", None)


def test_run_process_stops_a_slow_process_group(tmp_path):
    marker = tmp_path / "child.pid"
    code = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(marker)!r}, 'w').write(str(child.pid))\n"
        "print('waiting', flush=True)\n"
        "time.sleep(60)\n"
    )

    result = run_process([sys.executable, "-c", code], tmp_path, dict(os.environ), 2)

    assert result.exit_code is None
    assert result.error == "did not finish in 2 s"
    assert result.stdout == b"waiting\n"
    child = int(marker.read_text(encoding="utf-8"))
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("the child of the slow process still runs")


def test_run_process_names_a_command_that_is_not_found(tmp_path):
    result = run_process([str(tmp_path / "none")], tmp_path, {}, 5)

    assert result == Completed(None, b"", b"", "the command was not found")


def test_the_last_line_is_redacted_stripped_and_bounded(tmp_path):
    redact = Redactor({"work": tmp_path})

    assert last_line(b"", redact) is None
    assert last_line(b"\n  \n", redact) is None
    assert last_line(f"a\n  {tmp_path}/b  \n\n".encode(), redact) == "{work}/b"
    assert last_line(b"x" * (MAX_LINE + 5), redact) == "x" * MAX_LINE
    assert last_line(b"\xff ok", redact) == "\ufffd ok"
