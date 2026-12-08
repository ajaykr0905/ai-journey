"""Tests of the ai-journey-retro command line on small repositories."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_retro_git import partial_clone
from test_retro_report import small_ledger

from ai_journey import retro_cli
from ai_journey.kernel_launch_io import canonical_json_bytes
from ai_journey.retro_git import git_environment
from ai_journey.retro_report import DIGEST_FIELD, seal_report
from ai_journey.retro_verify import RetroVerificationError

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-retrospective.json"


def run(capsys, *argv):
    code = retro_cli.main([str(item) for item in argv])
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


@pytest.fixture
def small(tmp_path):
    builder, config = small_ledger(tmp_path / "repo")
    return builder, config, tmp_path / "out" / "ledger.json"


def clone_copy(builder, config, target, *options):
    """Clone the small repository with git options and copy its config into it."""

    subprocess.run(
        ["git", "clone", "-q", *options, builder.path.as_uri(), str(target)],
        check=True,
        env={
            **git_environment(),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        capture_output=True,
    )
    return copy_config(config, target)


def copy_config(config, target):
    copied = target / "config" / config.name
    copied.parent.mkdir(exist_ok=True)
    shutil.copyfile(config, copied)
    return copied


def shallow_copy(builder, config, target):
    """Clone the small repository at depth 1 and copy its config into the clone."""

    return clone_copy(builder, config, target, "--depth", "1")


def test_ledger_writes_a_canonical_report_and_verify_accepts_it(small, capsys):
    _, config, output = small
    code, lines, error = run(capsys, "ledger", "--config", config, "--output", output)

    assert code == retro_cli.EXIT_OK, error
    payload = output.read_bytes()
    report = json.loads(payload)
    assert payload == canonical_json_bytes(report) + b"\n"
    assert lines[-1] == f"retro_ledger={report[DIGEST_FIELD]}"
    assert lines[:-1] == retro_cli.report_lines(report)
    assert all(len(line) <= retro_cli.MAX_LINE for line in lines)
    assert (
        "retro pull day=71 date=2026-11-14 prs=85 reached_main=2026-11-15 behind=1"
        in lines
    )
    assert "retro pull day=72 date=2026-11-15 prs=- reached_main=- behind=-" in lines
    code, again, error = run(capsys, "verify", "--report", output, "--config", config)
    assert code == retro_cli.EXIT_OK, error
    assert again == [*lines[:-1], f"retro_verified={report[DIGEST_FIELD]}"]


def test_verify_rejects_a_resealed_change_and_names_the_field(small, capsys):
    _, config, output = small
    assert run(capsys, "ledger", "--config", config, "--output", output)[0] == 0
    report = json.loads(output.read_bytes())
    report.pop(DIGEST_FIELD)
    report["summary"]["most_days_behind"] = 0
    output.write_bytes(canonical_json_bytes(seal_report(report)) + b"\n")
    code, lines, error = run(capsys, "verify", "--report", output, "--config", config)

    assert code == retro_cli.EXIT_REJECTED and lines == []
    assert "summary.most_days_behind does not match" in error


def test_a_shallow_clone_exits_3_and_writes_nothing(small, capsys, tmp_path):
    builder, config, output = small
    shallow = shallow_copy(builder, config, tmp_path / "shallow")
    code, lines, error = run(capsys, "ledger", "--config", shallow, "--output", output)

    assert code == retro_cli.EXIT_UNAVAILABLE and lines == []
    assert "shallow" in error and "fetch-depth: 0" in error
    assert not output.parent.exists()
    good = tmp_path / "good.json"
    assert run(capsys, "ledger", "--config", config, "--output", good)[0] == 0
    code, lines, error = run(capsys, "verify", "--report", good, "--config", shallow)
    assert code == retro_cli.EXIT_UNAVAILABLE and lines == []
    assert "shallow or broken" in error


def test_a_shallow_entry_that_the_clone_lacks_changes_nothing(small, capsys, tmp_path):
    builder, config, output = small
    assert run(capsys, "ledger", "--config", config, "--output", output)[0] == 0
    copies = {}
    for name, options in (("full", ()), ("shallow", ("--depth", "1"))):
        copies[name] = clone_copy(builder, config, tmp_path / name, *options)
        with (tmp_path / name / ".git" / "shallow").open("a") as stream:
            stream.write("f" * 40 + "\n")

    # The full clone still holds the whole history: the same report verifies.
    again = tmp_path / "again.json"
    code, _, error = run(
        capsys, "ledger", "--config", copies["full"], "--output", again
    )
    assert code == retro_cli.EXIT_OK, error
    assert again.read_bytes() == output.read_bytes()
    code, _, error = run(
        capsys, "verify", "--report", output, "--config", copies["full"]
    )
    assert code == retro_cli.EXIT_OK, error
    # The depth-1 boundary still cuts the history for both commands.
    refused = tmp_path / "refused" / "ledger.json"
    for argv in (
        ("ledger", "--config", copies["shallow"], "--output", refused),
        ("verify", "--report", output, "--config", copies["shallow"]),
    ):
        code, lines, error = run(capsys, *argv)
        assert code == retro_cli.EXIT_UNAVAILABLE and lines == [], argv[0]
        assert "fetch-depth: 0" in error, argv[0]
    assert not refused.parent.exists()


def test_a_partial_clone_exits_3_from_both_commands(small, capsys, tmp_path):
    builder, config, output = small
    assert run(capsys, "ledger", "--config", config, "--output", output)[0] == 0

    for spec in ("blob:none", "tree:0"):
        clone = partial_clone(builder, spec, tmp_path / spec.replace(":", "-"))
        copied = copy_config(config, clone)
        refused = tmp_path / "refused" / "ledger.json"
        for argv in (
            ("ledger", "--config", copied, "--output", refused),
            ("verify", "--report", output, "--config", copied),
        ):
            code, lines, error = run(capsys, *argv)
            assert code == retro_cli.EXIT_UNAVAILABLE and lines == [], (spec, argv[0])
            assert "as a partial clone does" in error, (spec, argv[0])
            assert "without --filter" in error, (spec, argv[0])
        assert not refused.parent.exists()


def test_a_config_that_pins_a_tree_a_blob_or_a_tag_exits_2(small, capsys):
    builder, config, output = small
    typed = config.with_name("typed.json")
    builder.git("tag", "-a", "-m", "Pinned", "pinned", "HEAD")
    objects = (("HEAD^{tree}", "tree"), ("HEAD:README.md", "blob"), ("pinned", "tag"))

    for name, kind in objects:
        raw = json.loads(config.read_text(encoding="utf-8"))
        raw["commit"] = builder.git("rev-parse", name)
        typed.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        code, lines, error = run(
            capsys, "ledger", "--config", typed, "--output", output
        )
        assert code == retro_cli.EXIT_INVALID and lines == [], kind
        assert f"is a {kind}, not a commit" in error and "fetch" not in error
    assert not output.parent.exists()


def test_a_host_without_git_or_a_config_outside_git_exits_3(
    small, capsys, tmp_path, monkeypatch
):
    _, config, output = small
    plain = tmp_path / "plain" / config.name
    plain.parent.mkdir()
    shutil.copyfile(config, plain)
    code, _, error = run(capsys, "ledger", "--config", plain, "--output", output)

    assert code == retro_cli.EXIT_UNAVAILABLE
    assert "not inside a git repository" in error
    empty = tmp_path / "no-git"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    code, _, error = run(capsys, "ledger", "--config", config, "--output", output)
    assert code == retro_cli.EXIT_UNAVAILABLE
    assert "git is not installed" in error
    assert not output.parent.exists()


def test_an_invalid_config_or_a_refused_output_exits_2(small, capsys, tmp_path):
    _, config, output = small
    broken = config.with_name("broken.json")
    broken.write_text("{}\n")

    code, lines, error = run(capsys, "ledger", "--config", broken, "--output", output)
    assert code == retro_cli.EXIT_INVALID and lines == []
    assert error.startswith("retro ledger failed:")
    for target, message in (
        (config, "must not alias the config"),
        (tmp_path, "regular non-symlink file"),
    ):
        code, lines, error = run(
            capsys, "ledger", "--config", config, "--output", target
        )
        assert code == retro_cli.EXIT_INVALID and lines == [], target
        assert message in error
    code, _, error = run(
        capsys, "verify", "--report", tmp_path / "missing.json", "--config", config
    )
    assert code == retro_cli.EXIT_INVALID
    assert not output.parent.exists()


def test_a_failed_self_check_or_an_interrupt_writes_nothing(small, capsys, monkeypatch):
    _, config, output = small

    def refuse(*arguments, **keywords):
        raise RetroVerificationError("summary.commits does not match")

    monkeypatch.setattr(retro_cli, "verify_report", refuse)
    code, _, error = run(capsys, "ledger", "--config", config, "--output", output)
    assert code == retro_cli.EXIT_INVALID
    assert error.startswith("retro ledger failed: summary.commits")

    def stop(*arguments, **keywords):
        raise KeyboardInterrupt

    monkeypatch.setattr(retro_cli, "build_report", stop)
    code, _, error = run(capsys, "ledger", "--config", config, "--output", output)
    assert code == retro_cli.EXIT_INTERRUPTED
    assert error == "retro ledger interrupted\n"
    assert not output.parent.exists()


@pytest.mark.parametrize(
    "argv",
    (
        [],
        ["ledger", "--config", "x.json"],
        ["verify", "--report", "r.json"],
        ["ledger", "--conf", "x.json", "--output", "y.json"],
        ["ledg", "--config", "x.json", "--output", "y.json"],
    ),
)
def test_usage_errors_and_abbreviations_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as stopped:
        retro_cli.main(argv)

    assert stopped.value.code == retro_cli.EXIT_INVALID
    assert "usage: ai-journey-retro" in capsys.readouterr().err
