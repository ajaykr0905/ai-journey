"""Tests of the Day 90 platform command line and its exit codes."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey import platform_release_audit, platform_release_cli
from ai_journey.platform_release_cli import (
    EXIT_INTERRUPTED,
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    EXIT_UNAVAILABLE,
    PROG,
    REPORT_NAME,
    build_parser,
    main,
)
from ai_journey.platform_release_config import load_config
from ai_journey.platform_release_verify import (
    load_report,
    report_bytes,
    verified_line,
    verify_report,
)
from test_platform_release_audit import FakeHost, wheelhouse
from test_platform_release_audit import repository as audit_repository
from test_platform_release_gates import WORKFLOW, in_git_checkout, raw, repository
from test_platform_release_report import step_index
from test_platform_release_verify import DEEP, DEEP_LINE_STEPS, report_of, reseal

ROOT = Path(__file__).resolve().parents[1]
DONE = ROOT / "config/day-90-definition-of-done.json"


def run(capsys, *argv, **keywords):
    code = main(list(argv), **keywords)
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


def test_the_parser_names_the_program_and_refuses_abbreviations(capsys):
    assert PROG == "ai-journey-platform"
    assert (EXIT_OK, EXIT_REJECTED, EXIT_INVALID, EXIT_UNAVAILABLE) == (0, 1, 2, 3)
    assert EXIT_INTERRUPTED == 130
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.startswith(f"usage: {PROG} ")
    with pytest.raises(SystemExit) as stopped:
        build_parser().parse_args(["gates", "--conf", str(DONE)])
    assert stopped.value.code == 2


@pytest.mark.skipif(not in_git_checkout(), reason="the checkout has no git metadata")
def test_gates_pass_in_this_checkout(capsys):
    code, lines, err = run(capsys, "gates", "--config", str(DONE), "--root", str(ROOT))

    assert (code, err) == (EXIT_OK, "")
    assert len(lines) == 11
    assert lines[-1].startswith("gates conditions=10 ")
    assert lines[-1].endswith(" missing=0 holds=true")


def test_gates_exit_1_and_name_each_missing_item(tmp_path, capsys):
    root = repository(
        tmp_path,
        {".github/workflows/ci.yml": WORKFLOW, "README.md": "Some words.\n"},
    )
    config = tmp_path / "done.json"
    config.write_text(json.dumps(raw()), encoding="utf-8")

    code, lines, err = run(
        capsys, "gates", "--config", str(config), "--root", str(root)
    )

    assert code == EXIT_REJECTED
    assert "rejected: an evidence item is missing" in err
    assert lines[0].startswith("gate id=1 status=met paths=0/3 ci_jobs=1/1 quotes=0/1 ")
    assert any(
        line.startswith("missing id=4 kind=ci_job item='nvidia-preflight-contracts' ")
        for line in lines
    )
    assert lines[-1].endswith(" holds=false")


def test_gates_exit_2_on_an_invalid_config(tmp_path, capsys):
    config = tmp_path / "done.json"
    data = raw()
    data["conditions"][3]["status"] = "met-on-cpu"
    config.write_text(json.dumps(data), encoding="utf-8")

    for path in (config, tmp_path / "missing.json"):
        code, lines, err = run(capsys, "gates", "--config", str(path), "--root", ".")
        assert (code, lines) == (EXIT_INVALID, [])
        assert err.startswith("platform gates failed: ")


def test_gates_exit_3_without_a_git_work_tree(tmp_path, capsys, monkeypatch):
    code, lines, err = run(
        capsys, "gates", "--config", str(DONE), "--root", str(tmp_path)
    )

    assert (code, lines) == (EXIT_UNAVAILABLE, [])
    assert "unavailable" in err and "not a git work tree" in err

    def slow(argv, **keywords):
        raise subprocess.TimeoutExpired(argv, keywords["timeout"])

    monkeypatch.setattr(subprocess, "run", slow)
    code, lines, err = run(
        capsys, "gates", "--config", str(DONE), "--root", str(tmp_path)
    )
    assert (code, lines) == (EXIT_UNAVAILABLE, [])
    assert "git did not finish in 120 s" in err


def test_gates_exit_130_on_a_sigint(capsys, monkeypatch):
    def stop(*args, **keywords):
        raise KeyboardInterrupt

    monkeypatch.setattr(platform_release_cli, "check_gates", stop)
    code, lines, err = run(
        capsys,
        "gates",
        "--config",
        str(DONE),
        "--root",
        str(ROOT),
        git_runner=lambda argv: subprocess.CompletedProcess(
            argv, 0, stdout=str(ROOT).encode(), stderr=b""
        ),
    )

    assert (code, lines) == (EXIT_INTERRUPTED, [])
    assert err == "platform gates interrupted\n"


def test_the_module_runs_as_a_program():
    result = subprocess.run(
        [sys.executable, "-m", "ai_journey.platform_release_cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(f"usage: {PROG} ")


PLAN = ROOT / "config/day-90-platform-release.json"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is missing")


def audit_argv(tmp_path, *extra):
    root = audit_repository(tmp_path)
    find_links = wheelhouse(tmp_path)
    return [
        "audit",
        "--config",
        str(PLAN),
        "--output",
        str(tmp_path / "out"),
        "--find-links",
        str(find_links),
        "--root",
        str(root),
        *extra,
    ]


@needs_git
def test_audit_prints_each_step_writes_the_report_and_verifies_it(tmp_path, capsys):
    code, lines, err = run(capsys, *audit_argv(tmp_path), process_runner=FakeHost())

    assert (code, err) == (EXIT_OK, "")
    assert len(lines) == 30
    assert lines[0].startswith("step id=source-archive status=passed exit=0 seconds=")
    assert all(" status=passed exit=0 " in line for line in lines[:29])
    path = tmp_path / "out" / REPORT_NAME
    payload, report = load_report(path)
    assert payload == report_bytes(report)
    assert lines[-1] == (
        f"platform_audit={report['report_sha256']} steps=29 passed=29 failed=0 "
        "skipped=0 pinned_seals=14/14 isolated=true "
        f"wheel_sha256={report['wheel']['sha256']} report={path}"
    )

    code, lines, err = run(
        capsys, "verify", "--report", str(path), "--config", str(PLAN)
    )
    assert (code, err) == (EXIT_OK, "")
    assert lines == [verified_line(verify_report(report, load_config(PLAN)))]


@needs_git
def test_audit_with_a_failed_step_writes_the_report_and_exits_1(tmp_path, capsys):
    host = FakeHost(codes={"serving-recovery-run": 3})

    code, lines, err = run(capsys, *audit_argv(tmp_path), process_runner=host)

    assert code == EXIT_REJECTED
    assert err == (
        "platform audit rejected: step serving-recovery-run did not pass: "
        "exit code 3\n"
    )
    assert "step id=serving-recovery-run status=failed exit=3 " in lines[19]
    assert lines[19].endswith(" reason='exit code 3'")
    assert lines[20] == (
        "step id=serving-recovery-verify status=skipped exit=none seconds=none "
        "reason='serving-recovery-run did not pass'"
    )
    assert " failed=1 skipped=5 " in lines[-1]
    path = tmp_path / "out" / REPORT_NAME
    code, lines, err = run(
        capsys, "verify", "--report", str(path), "--config", str(PLAN)
    )
    assert (code, lines) == (EXIT_REJECTED, [])
    assert "did not pass: exit code 3" in err


@needs_git
def test_audit_resolves_a_relative_output_and_root(tmp_path, capsys, monkeypatch):
    audit_repository(tmp_path)
    wheelhouse(tmp_path)
    monkeypatch.chdir(tmp_path)

    code, lines, err = run(
        capsys,
        "audit",
        "--config",
        str(PLAN),
        "--output",
        "out",
        "--find-links",
        "wheelhouse",
        "--root",
        "repo",
        process_runner=FakeHost(),
    )

    assert (code, err) == (EXIT_OK, "")
    report = json.loads((tmp_path / "out" / REPORT_NAME).read_text(encoding="utf-8"))
    probe = next(item for item in report["steps"] if item["id"] == "probe-isolation")
    assert probe["argv"][1:3] == ["{output}/isolation_probe.py", "{repository}"]


@needs_git
def test_audit_exits_2_on_a_bad_config_or_output_and_3_without_git(tmp_path, capsys):
    argv = audit_argv(tmp_path)
    plan = tmp_path / "plan.json"
    plan.write_text('{"schema_version": 1}', encoding="utf-8")
    bad = list(argv)
    bad[bad.index(str(PLAN))] = str(plan)
    code, lines, err = run(capsys, *bad, process_runner=FakeHost())
    assert (code, lines) == (EXIT_INVALID, [])
    assert err.startswith("platform audit failed: ")

    (tmp_path / "out").mkdir()
    (tmp_path / "out/old.txt").write_text("old\n", encoding="utf-8")
    code, lines, err = run(capsys, *argv, process_runner=FakeHost())
    assert (code, lines) == (EXIT_INVALID, [])
    assert "new or empty" in err

    no_git = list(argv)
    no_git[no_git.index("--root") + 1] = str(tmp_path / "wheelhouse")
    no_git[no_git.index("--output") + 1] = str(tmp_path / "out2")
    code, lines, err = run(capsys, *no_git, process_runner=FakeHost())
    assert (code, lines) == (EXIT_UNAVAILABLE, [])
    assert "not a git work tree" in err


@needs_git
def test_audit_exits_3_without_the_setuptools_package(tmp_path, capsys, monkeypatch):
    real = platform_release_audit.metadata.version

    def version(name):
        if name == "setuptools":
            raise platform_release_audit.metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(platform_release_audit.metadata, "version", version)
    code, lines, err = run(capsys, *audit_argv(tmp_path), process_runner=FakeHost())

    assert (code, lines) == (EXIT_UNAVAILABLE, [])
    assert err == (
        "platform audit unavailable: the setuptools package is not installed for "
        "this Python\n"
    )
    assert not (tmp_path / "out").exists()


@needs_git
def test_audit_exits_130_on_a_sigint(tmp_path, capsys):
    def stop(argv, cwd, environment, timeout):
        if Path(argv[0]).name == "git":
            return FakeHost()(argv, cwd, environment, timeout)
        raise KeyboardInterrupt

    code, lines, err = run(capsys, *audit_argv(tmp_path), process_runner=stop)

    assert code == EXIT_INTERRUPTED
    assert err == "platform audit interrupted\n"


@pytest.mark.parametrize("identifier", DEEP_LINE_STEPS)
def test_verify_exits_1_on_a_resealed_report_with_a_deep_line(
    tmp_path, capsys, identifier
):
    report = report_of()
    report["steps"][step_index(identifier)]["last_stdout_line"] = DEEP
    path = tmp_path / "deep.json"
    path.write_bytes(report_bytes(reseal(report)))

    code, lines, err = run(
        capsys, "verify", "--report", str(path), "--config", str(PLAN)
    )

    assert (code, lines) == (EXIT_REJECTED, [])
    assert err.startswith("platform verify rejected: the report facts break the")


@needs_git
def test_verify_exits_1_on_a_tampered_report_and_2_on_bad_files(tmp_path, capsys):
    run(capsys, *audit_argv(tmp_path), process_runner=FakeHost())
    path = tmp_path / "out" / REPORT_NAME
    report = json.loads(path.read_text(encoding="utf-8"))
    report["summary"]["passed"] = 28
    tampered = tmp_path / "tampered.json"
    tampered.write_bytes(report_bytes(report))

    code, lines, err = run(
        capsys, "verify", "--report", str(tampered), "--config", str(PLAN)
    )
    assert (code, lines) == (EXIT_REJECTED, [])
    assert "seal does not match" in err

    for report_path, config in (
        (tmp_path / "missing.json", PLAN),
        (path, tmp_path / "missing.json"),
    ):
        code, lines, err = run(
            capsys, "verify", "--report", str(report_path), "--config", str(config)
        )
        assert (code, lines) == (EXIT_INVALID, [])
        assert err.startswith("platform verify failed: ")
