"""The Day 88 CLI runs, verifies, refuses bad paths and exits 3 without torch."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from ai_journey.spec_decode_cli import (
    EXIT_INTERRUPTED,
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    EXIT_UNAVAILABLE,
    PROG,
    build_parser,
    main,
)
from ai_journey.spec_decode_config import SpecDecodeError
from test_spec_decode_config import small_mapping
from test_spec_decode_report import fake_runner

ROOT = Path(__file__).resolve().parents[1]
LOAD = (1.0, 1.0, 1.0)


def fake_torch(available=False):
    mps = SimpleNamespace(is_built=lambda: True, is_available=lambda: available)
    return SimpleNamespace(backends=SimpleNamespace(mps=mps))


def importer(module):
    def import_module(name):
        assert name == "torch"
        if isinstance(module, Exception):
            raise module
        return module

    return import_module


def write_config(path, **changes):
    path.write_text(json.dumps(small_mapping(**changes)), encoding="utf-8")
    return path


def synthetic_run(tmp_path, *extra, module=None, runner=fake_runner, **changes):
    config = write_config(tmp_path / "config.json", devices=["cpu", "mps"], **changes)
    output = tmp_path / "out" / "report.json"
    code = main(
        ["run", "--config", str(config), "--output", str(output), *extra],
        runner=runner,
        load_average=lambda: LOAD,
        importer=importer(fake_torch() if module is None else module),
    )
    return code, config, output


def test_a_synthetic_run_writes_a_report_that_verifies(tmp_path, capsys):
    code, config, output = synthetic_run(tmp_path)
    lines = capsys.readouterr().out.splitlines()

    assert code == EXIT_OK
    assert lines[-1].startswith("spec_decode_synthetic_timing=")
    assert "skipped=mps:mps_unavailable" in lines[-1]
    assert "measured=false vllm=false" in lines[-1]
    assert sum(" side=cpu-" in line and "acceptance_rate=" in line for line in lines)
    assert sum(" speedup side=" in line for line in lines) == 4
    assert main(["verify", "--report", str(output), "--config", str(config)]) == EXIT_OK
    assert capsys.readouterr().out.startswith("verified_spec_decode_synthetic_timing=")


def test_the_parser_uses_the_program_name_and_no_abbreviations():
    parser = build_parser()

    assert parser.prog == PROG == "ai-journey-spec-decode"
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--conf", "x.json", "--output", "y.json"])


def test_run_exits_3_without_torch_and_writes_nothing(tmp_path, capsys):
    code, _, output = synthetic_run(tmp_path, module=ImportError("no torch"))

    assert code == EXIT_UNAVAILABLE
    assert "torch_not_importable" in capsys.readouterr().err
    assert not output.parent.exists()


def test_run_exits_3_when_it_requires_mps_that_cannot_run(tmp_path, capsys):
    code, _, output = synthetic_run(tmp_path, "--require-mps")

    assert code == EXIT_UNAVAILABLE
    assert "requires MPS: mps_unavailable" in capsys.readouterr().err
    assert not output.parent.exists()


def test_a_broken_torch_library_also_exits_3(tmp_path):
    code, _, output = synthetic_run(tmp_path, module=OSError("dlopen failed"))

    assert code == EXIT_UNAVAILABLE
    assert not output.parent.exists()


def test_requiring_mps_of_a_config_without_mps_is_an_invalid_input(tmp_path, capsys):
    config = write_config(tmp_path / "config.json")
    output = tmp_path / "out" / "report.json"

    code = main(
        ["run", "--config", str(config), "--output", str(output), "--require-mps"],
        runner=fake_runner,
        importer=importer(fake_torch(available=True)),
    )

    assert code == EXIT_INVALID
    assert "declares no mps" in capsys.readouterr().err
    assert not output.parent.exists()


def test_run_refuses_an_output_that_aliases_the_config(tmp_path, capsys):
    config = write_config(tmp_path / "config.json")

    code = main(
        ["run", "--config", str(config), "--output", str(config)],
        runner=fake_runner,
        importer=importer(fake_torch()),
    )

    assert code == EXIT_INVALID
    assert "alias" in capsys.readouterr().err


def test_run_refuses_an_invalid_config_and_writes_nothing(tmp_path):
    code, _, output = synthetic_run(tmp_path, repeats=1)

    assert code == EXIT_INVALID
    assert not output.parent.exists()


def test_a_run_that_fails_a_token_check_exits_2_and_writes_nothing(tmp_path, capsys):
    def failing(config, **keywords):
        raise SpecDecodeError(
            "cpu-ngram-k2 timed pass 0: request 3 returned other tokens"
        )

    code, _, output = synthetic_run(tmp_path, runner=failing)

    assert code == EXIT_INVALID
    assert "request 3 returned other tokens" in capsys.readouterr().err
    assert not output.exists()


def test_a_sigint_exits_130_and_writes_nothing(tmp_path, capsys):
    def interrupted(config, **keywords):
        raise KeyboardInterrupt

    code, _, output = synthetic_run(tmp_path, runner=interrupted)

    assert code == EXIT_INTERRUPTED == 130
    assert "interrupted" in capsys.readouterr().err
    assert not output.exists()


def test_verify_rejects_a_tampered_or_reformatted_report(tmp_path, capsys):
    _, config, output = synthetic_run(tmp_path)
    report = json.loads(output.read_text())
    reformatted = tmp_path / "reformatted.json"
    reformatted.write_text(json.dumps(report, indent=1) + "\n")
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    unsigned["sides"][0]["passes"][0]["times"][0][0] += 1
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(seal_report(unsigned), sort_keys=True))
    other = write_config(tmp_path / "other.json", repeats=4)
    capsys.readouterr()

    assert main(["verify", "--report", str(reformatted)]) == EXIT_REJECTED
    assert "not canonical" in capsys.readouterr().err
    assert main(["verify", "--report", str(tampered)]) == EXIT_REJECTED
    assert "does not match its rebuild" in capsys.readouterr().err
    assert (
        main(["verify", "--report", str(output), "--config", str(other)])
        == EXIT_REJECTED
    )
    assert "another config" in capsys.readouterr().err
    assert main(["verify", "--report", str(tmp_path / "missing.json")]) == EXIT_INVALID


def test_usage_errors_exit_2():
    with pytest.raises(SystemExit) as raised:
        main(["run", "--config", "x.json"])
    assert raised.value.code == 2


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
    "from ai_journey.spec_decode_cli import main; "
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
    assert verified.stdout.startswith("verified_spec_decode_synthetic_timing=")
    assert stopped.returncode == EXIT_UNAVAILABLE, stopped.stderr
    assert "torch_not_importable" in stopped.stderr
    assert not fresh.parent.exists()


def test_run_exits_3_on_a_host_without_os_getloadavg(tmp_path):
    # The run records the load around each pass, so it cannot run there.
    config = write_config(tmp_path / "config.json")
    output = tmp_path / "out" / "report.json"
    code = (
        "import os, sys; del os.getloadavg; "
        "from ai_journey.spec_decode_cli import main; "
        "raise SystemExit(main(sys.argv[1:]))"
    )

    stopped = run_isolated(
        code, "run", "--config", str(config), "--output", str(output)
    )

    assert stopped.returncode == EXIT_UNAVAILABLE, stopped.stderr
    assert "os.getloadavg" in stopped.stderr
    assert "Traceback" not in stopped.stderr
    assert not output.parent.exists()


def test_verify_works_on_a_host_without_os_getloadavg(tmp_path):
    # Windows Python has no os.getloadavg, and verify never reads the load.
    _, config, output = synthetic_run(tmp_path)

    verified = run_isolated(
        "import os; del os.getloadavg; " + BLOCKED,
        "verify",
        "--report",
        str(output),
        "--config",
        str(config),
    )

    assert verified.returncode == EXIT_OK, verified.stderr
    assert verified.stdout.startswith("verified_spec_decode_synthetic_timing=")


def test_a_real_cpu_run_prints_a_measurement(tmp_path, capsys):
    config = write_config(tmp_path / "config.json")
    output = tmp_path / "report.json"

    code = main(
        ["run", "--config", str(config), "--output", str(output)],
        load_average=lambda: LOAD,
    )

    assert code == EXIT_OK
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].startswith("spec_decode_measurement=")
    assert "devices=cpu skipped=none timed_passes=15 checked_passes=20" in lines[-1]
    assert json.loads(output.read_text())["measured"] is True
