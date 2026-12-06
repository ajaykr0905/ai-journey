"""The Day 89 CLI runs, verifies and exits with its documented codes."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from ai_journey.radix_serve_cli import (
    EXIT_INTERRUPTED,
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    EXIT_UNAVAILABLE,
    main,
)
from test_radix_serve_config import small_mapping
from test_radix_serve_report import synthetic_runner

ROOT = Path(__file__).resolve().parents[1]
LOAD = (1.5, 1.25, 1.0)


def write_config(path, **changes):
    path.write_text(json.dumps(small_mapping(**changes)), encoding="utf-8")
    return path


def synthetic_run(tmp_path, capsys=None):
    config = write_config(tmp_path / "config.json")
    output = tmp_path / "report.json"
    code = main(
        ["run", "--config", str(config), "--output", str(output)],
        runner=synthetic_runner(),
        load_average=lambda: LOAD,
    )
    return code, config, output


def fake_torch(available):
    mps = SimpleNamespace(is_built=lambda: True, is_available=lambda: available)
    return SimpleNamespace(backends=SimpleNamespace(mps=mps))


def importer(module):
    def import_module(name):
        assert name == "torch"
        if isinstance(module, Exception):
            raise module
        return module

    return import_module


def test_a_synthetic_run_writes_a_canonical_report_that_verifies(tmp_path, capsys):
    code, config, output = synthetic_run(tmp_path)
    lines = capsys.readouterr().out.splitlines()

    assert code == EXIT_OK
    report = json.loads(output.read_text(encoding="utf-8"))
    assert output.read_bytes() == canonical_json_bytes(report) + b"\n"
    assert lines[-1].startswith(f"radix_serve_synthetic_timing={report[DIGEST_FIELD]}")
    assert "measured=false" in lines[-1]
    assert "sglang=false vllm=false" in lines[-1]
    assert sum(" side=" in line for line in lines) == 24
    assert sum(" fit device=" in line for line in lines) == 2
    assert main(["verify", "--report", str(output), "--config", str(config)]) == 0
    assert capsys.readouterr().out.startswith(
        f"verified_radix_serve_synthetic_timing={report[DIGEST_FIELD]}"
    )


def test_verify_rejects_another_config_and_a_tampered_file(tmp_path, capsys):
    _, _, output = synthetic_run(tmp_path)
    capsys.readouterr()
    other = write_config(tmp_path / "other.json", repeats=4)

    assert (
        main(["verify", "--report", str(output), "--config", str(other)])
        == EXIT_REJECTED
    )
    assert "another config" in capsys.readouterr().err
    report = json.loads(output.read_text(encoding="utf-8"))
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    unsigned["fits"][0]["r_squared"] = 1.0
    output.write_bytes(canonical_json_bytes(seal_report(unsigned)) + b"\n")
    assert main(["verify", "--report", str(output)]) == EXIT_REJECTED
    assert "fits does not match" in capsys.readouterr().err
    assert main(["verify", "--report", str(tmp_path / "missing.json")]) == EXIT_INVALID


@pytest.mark.parametrize(
    ("module", "require", "devices"),
    [
        (ImportError("no torch"), False, ["cpu"]),
        (fake_torch(available=False), True, ["cpu", "mps"]),
    ],
)
def test_a_missing_runtime_exits_3_and_writes_nothing(
    tmp_path, capsys, module, require, devices
):
    config = write_config(tmp_path / "config.json", devices=devices)
    output = tmp_path / "fresh" / "report.json"
    argv = ["run", "--config", str(config), "--output", str(output)]

    code = main(
        argv + (["--require-mps"] if require else []),
        runner=synthetic_runner(),
        load_average=lambda: LOAD,
        importer=importer(module),
    )

    assert code == EXIT_UNAVAILABLE
    assert "unavailable" in capsys.readouterr().err
    assert not output.parent.exists()


def test_inputs_that_cannot_work_exit_2(tmp_path, capsys):
    config = write_config(tmp_path / "config.json")
    output = tmp_path / "report.json"

    assert (
        main(
            ["run", "--config", str(config), "--output", str(output), "--require-mps"],
            runner=synthetic_runner(),
            load_average=lambda: LOAD,
        )
        == EXIT_INVALID
    )
    assert "declares no mps" in capsys.readouterr().err
    assert (
        main(
            ["run", "--config", str(config), "--output", str(config)],
            runner=synthetic_runner(),
            load_average=lambda: LOAD,
        )
        == EXIT_INVALID
    )
    assert not output.exists()
    with pytest.raises(SystemExit) as raised:
        main(["run", "--config", str(config)])
    assert raised.value.code == 2


def test_an_interrupted_run_exits_130_and_writes_nothing(tmp_path, capsys):
    config = write_config(tmp_path / "config.json")
    output = tmp_path / "report.json"

    def interrupted(*_, **__):
        raise KeyboardInterrupt

    code = main(
        ["run", "--config", str(config), "--output", str(output)],
        runner=interrupted,
        load_average=lambda: LOAD,
    )

    assert code == EXIT_INTERRUPTED
    assert "interrupted" in capsys.readouterr().err
    assert not output.exists()


def run_isolated(code, *arguments):
    return subprocess.run(
        [sys.executable, "-c", code, *arguments],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )


BLOCKED = (
    "import sys; sys.modules['torch'] = None; "
    "from ai_journey.radix_serve_cli import main; "
    "raise SystemExit(main(sys.argv[1:]))"
)


def test_without_torch_verify_works_and_run_exits_3(tmp_path):
    _, config, output = synthetic_run(tmp_path)
    fresh = tmp_path / "fresh" / "report.json"

    verified = run_isolated(BLOCKED, "verify", "--report", str(output))
    stopped = run_isolated(
        BLOCKED, "run", "--config", str(config), "--output", str(fresh)
    )

    assert verified.returncode == EXIT_OK, verified.stderr
    assert verified.stdout.startswith("verified_radix_serve_synthetic_timing=")
    assert stopped.returncode == EXIT_UNAVAILABLE, stopped.stderr
    assert "torch_not_importable" in stopped.stderr
    assert not fresh.parent.exists()


def test_without_load_averages_verify_works_and_run_exits_3(tmp_path):
    _, config, output = synthetic_run(tmp_path)
    fresh = tmp_path / "fresh" / "report.json"
    code = (
        "import os, sys; del os.getloadavg; "
        "from ai_journey.radix_serve_cli import main; "
        "raise SystemExit(main(sys.argv[1:]))"
    )

    verified = run_isolated(code, "verify", "--report", str(output))
    stopped = run_isolated(code, "run", "--config", str(config), "--output", str(fresh))

    assert verified.returncode == EXIT_OK, verified.stderr
    assert stopped.returncode == EXIT_UNAVAILABLE, stopped.stderr
    assert "os.getloadavg" in stopped.stderr
    assert not fresh.parent.exists()


def test_a_real_cpu_run_prints_a_measurement(tmp_path, capsys):
    config = write_config(tmp_path / "config.json")
    output = tmp_path / "report.json"

    code = main(["run", "--config", str(config), "--output", str(output)])

    lines = capsys.readouterr().out.splitlines()
    assert code == EXIT_OK
    assert lines[-1].startswith("radix_serve_measurement=")
    assert "mismatched_sequences=0 scope=local_engine_this_host" in lines[-1]
    assert json.loads(output.read_text(encoding="utf-8"))["measured"] is True


def test_a_real_run_with_a_stand_in_load_reader_exits_2(tmp_path, capsys):
    config = write_config(tmp_path / "config.json")
    output = tmp_path / "report.json"

    code = main(
        ["run", "--config", str(config), "--output", str(output)],
        load_average=lambda: LOAD,
    )

    assert code == EXIT_INVALID
    assert "must read os.getloadavg" in capsys.readouterr().err
    assert not output.exists()
