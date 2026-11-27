import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey.gloo_cli import (
    EXIT_INTERRUPTED,
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    EXIT_UNAVAILABLE,
    build_parser,
    main,
)
from ai_journey.gloo_launch import (
    GlooLaunchError,
    GlooUnavailableError,
    WorldRun,
    gloo_settings,
)
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from test_gloo_launch import requires_gloo
from test_gloo_report import small_mapping, steady_load, synthetic_runner

ROOT = Path(__file__).resolve().parents[1]
PINNED = "config/day-83-gloo-allreduce.json"


def write_config(tmp_path, **changes):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(small_mapping(**changes)), encoding="utf-8")
    return path


def synthetic_main(argv):
    ticks = iter(range(0, 10**12, 10**9))
    return main(
        argv,
        runner=synthetic_runner(),
        clock=lambda: next(ticks),
        load_average=steady_load,
    )


def test_run_then_verify_a_synthetic_report(tmp_path, capsys):
    config = write_config(tmp_path)
    output = tmp_path / "out" / "report.json"

    assert (
        synthetic_main(["run", "--config", str(config), "--output", str(output)]) == 0
    )
    printed = capsys.readouterr().out.splitlines()
    assert (
        printed[0]
        == "synthetic_timing load_average before=1.50,1.25,1.00 after=1.50,1.25,1.00"
    )
    assert any(
        line.startswith("synthetic_timing world=8 bytes=262144 ") for line in printed
    )
    assert any(line.startswith("synthetic_timing fit world=4 ") for line in printed)
    assert any(line.startswith("synthetic_timing ring world=8 ") for line in printed)
    assert printed[-1].startswith("gloo_allreduce_synthetic_timing=")
    assert "measured=false nccl=false gpu=false" in printed[-1]

    report = json.loads(output.read_text())
    assert output.read_bytes().endswith(b"}\n")
    assert main(["verify", "--report", str(output), "--config", str(config)]) == EXIT_OK
    line = capsys.readouterr().out.strip()
    assert line.startswith(
        f"verified_gloo_allreduce_synthetic_timing={report[DIGEST_FIELD]}"
    )
    assert "worlds=2,4,8 sizes=5 timed_samples=280 checked_results=350" in line


def test_a_host_without_gloo_exits_3_and_writes_nothing(tmp_path, capsys):
    config = write_config(tmp_path)
    output = tmp_path / "never" / "report.json"

    def unavailable():
        raise GlooUnavailableError("this torch build has no gloo backend")

    code = main(
        ["run", "--config", str(config), "--output", str(output)],
        availability=unavailable,
    )

    assert code == EXIT_UNAVAILABLE
    assert (
        "unavailable: this torch build has no gloo backend" in capsys.readouterr().err
    )
    assert not output.parent.exists()


def test_run_exits_3_where_torch_cannot_be_imported(tmp_path):
    output = tmp_path / "never" / "report.json"
    argv = ["run", "--config", str(ROOT / PINNED), "--output", str(output)]
    script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from ai_journey.gloo_cli import main\n"
        f"raise SystemExit(main({argv!r}))\n"
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == EXIT_UNAVAILABLE
    assert "run unavailable: torch is not installed" in completed.stderr
    assert not output.parent.exists()


def test_a_tampered_or_reformatted_report_is_rejected(tmp_path, capsys):
    config = write_config(tmp_path)
    output = tmp_path / "report.json"
    assert (
        synthetic_main(["run", "--config", str(config), "--output", str(output)]) == 0
    )
    report = json.loads(output.read_text())

    reformatted = tmp_path / "pretty.json"
    reformatted.write_text(json.dumps(report, indent=1) + "\n")
    tampered = tmp_path / "tampered.json"
    report["worlds"][0]["sizes"][0]["rank_samples_ns"][0][0] += 1
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    tampered.write_text(json.dumps(seal_report(unsigned), sort_keys=True))
    capsys.readouterr()

    assert main(["verify", "--report", str(reformatted)]) == EXIT_REJECTED
    assert "not canonical" in capsys.readouterr().err
    assert main(["verify", "--report", str(tampered)]) == EXIT_REJECTED
    assert "rejected" in capsys.readouterr().err


def test_a_report_of_another_config_is_rejected(tmp_path, capsys):
    config = write_config(tmp_path)
    output = tmp_path / "report.json"
    assert (
        synthetic_main(["run", "--config", str(config), "--output", str(output)]) == 0
    )
    other = tmp_path / "other.json"
    other.write_text(json.dumps(small_mapping(iterations=5)))

    assert main(["verify", "--report", str(output), "--config", str(other)]) == 1
    assert "the given config" in capsys.readouterr().err


def test_bad_inputs_and_refused_outputs_exit_2(tmp_path, capsys):
    config = write_config(tmp_path)
    broken = tmp_path / "broken.json"
    broken.write_text('{"schema_version": 1}')
    before = config.read_bytes()

    assert (
        synthetic_main(["run", "--config", str(config), "--output", str(config)]) == 2
    )
    assert config.read_bytes() == before
    assert (
        synthetic_main(
            ["run", "--config", str(broken), "--output", str(tmp_path / "x")]
        )
        == 2
    )
    assert main(["verify", "--report", str(tmp_path / "missing.json")]) == EXIT_INVALID
    assert "failed" in capsys.readouterr().err


def test_a_run_whose_own_report_fails_verification_exits_2(tmp_path, capsys):
    config = write_config(tmp_path)
    output = tmp_path / "report.json"

    def other_interface(plan, *, timeout_seconds, grace_seconds):
        run = synthetic_runner()(
            plan, timeout_seconds=timeout_seconds, grace_seconds=grace_seconds
        )
        return WorldRun(
            plan=plan,
            settings=gloo_settings("eth0", plan.threads_per_rank),
            results=tuple({**record, "interface": "eth0"} for record in run.results),
            elapsed_ns=run.elapsed_ns,
            log_bytes=run.log_bytes,
        )

    ticks = iter(range(0, 10**12, 10**9))
    code = main(
        ["run", "--config", str(config), "--output", str(output)],
        runner=other_interface,
        clock=lambda: next(ticks),
        load_average=steady_load,
    )

    assert code == EXIT_INVALID
    assert (
        "run failed: world 2: the interface must be loopback" in capsys.readouterr().err
    )
    assert not output.exists()


def test_a_sigint_during_a_run_exits_130_without_a_report(tmp_path, capsys):
    config = write_config(tmp_path)
    output = tmp_path / "never" / "report.json"

    def interrupted(plan, *, timeout_seconds, grace_seconds):
        raise KeyboardInterrupt

    code = main(
        ["run", "--config", str(config), "--output", str(output)],
        runner=interrupted,
        load_average=steady_load,
    )

    assert code == EXIT_INTERRUPTED
    assert capsys.readouterr().err.strip() == "gloo-allreduce run interrupted"
    assert not output.parent.exists()


def test_a_failed_world_exits_2_without_a_report(tmp_path, capsys):
    config = write_config(tmp_path)
    output = tmp_path / "report.json"

    def failing(plan, *, timeout_seconds, grace_seconds):
        raise GlooLaunchError("rank 1 exited with code 1; log tail: boom")

    code = main(
        ["run", "--config", str(config), "--output", str(output)],
        runner=failing,
        load_average=steady_load,
    )

    assert code == EXIT_INVALID
    assert "rank 1 exited with code 1" in capsys.readouterr().err
    assert not output.exists()


def test_a_debug_wrapper_in_the_environment_exits_2_without_a_report(
    tmp_path, capsys, monkeypatch
):
    config = write_config(tmp_path)
    output = tmp_path / "never" / "report.json"
    monkeypatch.setenv("TORCH_DISTRIBUTED_DEBUG", "DETAIL")

    code = main(
        ["run", "--config", str(config), "--output", str(output)],
        load_average=steady_load,
        availability=lambda: "2.15.0",
    )

    assert code == EXIT_INVALID
    assert "TORCH_DISTRIBUTED_DEBUG=DETAIL changes" in capsys.readouterr().err
    assert not output.parent.exists()


def test_the_parser_refuses_abbreviations_and_missing_arguments():
    with pytest.raises(SystemExit) as stopped:
        build_parser().parse_args(["run", "--conf", "x", "--output", "y"])
    assert stopped.value.code == 2
    with pytest.raises(SystemExit):
        build_parser().parse_args(["verify"])


@requires_gloo
def test_the_module_runs_and_verifies_a_real_tiny_gloo_sweep(tmp_path):
    config = write_config(tmp_path, world_sizes=(2,), max_bytes=16384, iterations=3)
    output = tmp_path / "real.json"
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    command = [sys.executable, "-m", "ai_journey.gloo_cli"]

    run = subprocess.run(
        [*command, "run", "--config", str(config), "--output", str(output)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines()[-1].startswith("gloo_allreduce_measurement=")
    verify = subprocess.run(
        [*command, "verify", "--report", str(output), "--config", str(config)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert verify.returncode == 0, verify.stderr
    assert "verified_gloo_allreduce_measurement=" in verify.stdout
    assert "mismatched_results=0 scope=cpu_gloo_loopback_this_host" in verify.stdout
