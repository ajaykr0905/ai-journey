"""Tests of the Day 90 platform command line and its exit codes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey import platform_release_cli
from ai_journey.platform_release_cli import (
    EXIT_INTERRUPTED,
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    EXIT_UNAVAILABLE,
    PROG,
    build_parser,
    main,
)
from test_platform_release_gates import WORKFLOW, in_git_checkout, raw, repository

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
