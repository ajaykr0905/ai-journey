"""Tests of the Day 90 demo: a real local server kill, telemetry and checks."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import test_radix_serve_config
from ai_journey import serving_recovery_cli, telemetry_traces_cli
from ai_journey.platform_release_cli import EXIT_INVALID, EXIT_OK, EXIT_REJECTED, main
from ai_journey.platform_release_demo import (
    BOUNDARY,
    INPUTS,
    RADIX_SERVE_CONFIG,
    TORCH_SKIP,
    DemoFailedError,
    radix_serve_line,
    run_demo,
)
from ai_journey.platform_release_io import PlatformReleaseError

ROOT = Path(__file__).resolve().parents[1]
# The tiny CPU config of the Day 89 radix-serve CI job, as that job writes it.
CI_TINY = {
    **test_radix_serve_config.small_mapping(),
    "name": "day-89-radix-serve-ci-correctness",
}
# The summary words that the radix-serve CI job requires of its tiny run.
CI_TINY_WORDS = (
    " devices=cpu skipped=none timed_passes=72 checked_passes=96 "
    "checked_sequences=384 mismatched_sequences=0 scope=local_engine_this_host "
)
NUMBER = r"[0-9]+(?:\.[0-9]+)?"
# The attempt counts, the duplicate executions, the span count and the times
# change from run to run. The Day 70 server does not deduplicate keys, so a
# kill can make a retry run a request again.
LINES = (
    "demo serving: requests=48 succeeded=48 failed=0 attempts=[0-9]+ "
    "failed_attempts=[1-9][0-9]* duplicate_executions=[0-9]+",
    "demo fault: signal=SIGKILL after_acknowledged=16 server_lifetimes=2",
    f"demo recovery_ms: detection={NUMBER} restart={NUMBER} "
    f"slo_recovery={NUMBER} unavailability={NUMBER}",
    "demo worker: work_items=20 final_items=20 omitted=0 duplicated_committed=0 "
    "killed_exit_code=-9",
    "demo metrics: families=28 series=45 samples=171 recording_rules=3 "
    "alerting_rules=11 firing_alerts=0",
    "demo traces: spans=[1-9][0-9]* traces=2",
    "demo dashboard: panels=7 targets=12",
    "demo verified: serving=true worker=true metrics=true traces=true "
    "dashboard=true",
    re.escape(TORCH_SKIP),
    re.escape(BOUNDARY),
    f"platform_demo passed=true seconds={NUMBER}",
)
# The traces have one span for each client attempt and one for each request.
# The serving run adds 7 spans: the run, two server lifetimes and four phases.
# The worker run adds 6 spans: the run, two attempts and three phases.
FIXED_SPANS = 7 + 6


def spans_follow_attempts(serving, traces):
    """Whether the span count of the traces line follows the serving line."""

    requests = int(re.search(r" requests=([0-9]+) ", serving)[1])
    attempts = int(re.search(r" attempts=([0-9]+) ", serving)[1])
    spans = int(re.search(r" spans=([0-9]+) ", traces)[1])
    return spans == attempts + requests + FIXED_SPANS


def no_torch(name):
    return None if name == "torch" else importlib.util.find_spec(name)


def test_the_demo_config_is_the_tiny_config_of_the_radix_serve_ci_job():
    path = ROOT / RADIX_SERVE_CONFIG

    assert json.loads(path.read_text(encoding="ascii")) == CI_TINY
    assert path.read_bytes() == (json.dumps(CI_TINY, indent=2) + "\n").encode()
    assert CI_TINY["load"]["devices"] == ["cpu"]


def test_the_demo_command_prints_its_lines_and_keeps_the_evidence(tmp_path, capsys):
    output = tmp_path / "demo"

    code = main(
        ["demo", "--output", str(output), "--root", str(ROOT)], find_spec=no_torch
    )
    lines = capsys.readouterr().out.splitlines()

    assert code == EXIT_OK
    assert len(lines) == len(LINES) == 11
    for line, pattern in zip(lines, LINES, strict=True):
        assert re.fullmatch(pattern, line), line
    assert spans_follow_attempts(lines[0], lines[5]), (lines[0], lines[5])
    export = json.loads((output / "traces/traces.otlp.json").read_text("utf-8"))
    names = [
        span["name"]
        for resource in export["resourceSpans"]
        for scope in resource["scopeSpans"]
        for span in scope["spans"]
    ]
    attempts = int(re.search(r" attempts=([0-9]+) ", lines[0])[1])
    assert names.count("POST /generate") == attempts
    assert names.count("serving request") == 48
    assert len(names) == attempts + 48 + FIXED_SPANS
    for item in (
        "serving/report.json",
        "worker/report.json",
        "metrics/metrics.prom",
        "metrics/rules.yml",
        "traces/traces.otlp.json",
        "dashboard/dashboard.json",
    ):
        assert (output / item).is_file(), item
    assert not (output / "radix-serve.json").exists()


def test_the_lines_accept_the_counts_that_change_from_run_to_run():
    # 20 demo runs on one host made 56, 58 or 60 attempts.
    for attempts, spans in ((56, 117), (58, 119), (60, 121)):
        serving = (
            f"demo serving: requests=48 succeeded=48 failed=0 attempts={attempts} "
            f"failed_attempts={attempts - 48} duplicate_executions=0"
        )
        traces = f"demo traces: spans={spans} traces=2"

        assert re.fullmatch(LINES[0], serving), serving
        assert re.fullmatch(LINES[5], traces), traces
        assert spans_follow_attempts(serving, traces)
    assert not spans_follow_attempts(serving, "demo traces: spans=117 traces=2")
    assert re.fullmatch(LINES[0], serving.replace("executions=0", "executions=1"))


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not importable"
)
def test_with_torch_the_demo_runs_the_tiny_radix_serve_config(tmp_path):
    line = radix_serve_line(tmp_path, ROOT)

    assert line.startswith("demo radix-serve: radix_serve_measurement=")
    assert CI_TINY_WORDS in line
    assert (tmp_path / "radix-serve.json").is_file()


def test_without_torch_the_demo_says_why_it_skips_radix_serve(tmp_path):
    assert radix_serve_line(tmp_path, ROOT, find_spec=no_torch) == TORCH_SKIP
    assert list(tmp_path.iterdir()) == []


def test_the_demo_refuses_a_bad_output_or_a_root_with_no_inputs(tmp_path):
    full = tmp_path / "full"
    full.mkdir()
    (full / "x.txt").write_text("x\n", encoding="utf-8")

    with pytest.raises(PlatformReleaseError, match="new or empty"):
        run_demo(full, root=ROOT)
    with pytest.raises(PlatformReleaseError, match="outside the repository"):
        run_demo(ROOT / "demo-output", root=ROOT)
    with pytest.raises(PlatformReleaseError, match=f"{INPUTS[0]} is not in"):
        run_demo(tmp_path / "out", root=tmp_path)
    assert not (tmp_path / "out").exists()
    assert not (ROOT / "demo-output").exists()


def test_a_failed_component_fails_the_demo(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(serving_recovery_cli, "main", lambda argv: 3)

    with pytest.raises(
        DemoFailedError, match="serving-recovery run exited with code 3"
    ):
        run_demo(tmp_path / "out", root=ROOT, find_spec=no_torch)

    code = main(["demo", "--output", str(tmp_path / "again"), "--root", str(ROOT)])
    assert code == EXIT_REJECTED
    assert (
        "platform demo rejected: serving-recovery run exited" in capsys.readouterr().err
    )


def test_a_verifier_that_reads_another_report_fails_the_demo(tmp_path, monkeypatch):
    real = telemetry_traces_cli.main

    def other(argv):
        code = real(argv)
        if argv[0] == "verify" and "dashboard" in argv[2]:
            print(json.dumps({"verified": True, "report_sha256": "0" * 64}))
        return code

    monkeypatch.setattr(telemetry_traces_cli, "main", other)

    with pytest.raises(DemoFailedError, match="dashboard verify did not verify"):
        run_demo(tmp_path / "out", root=ROOT, find_spec=no_torch)


def test_the_demo_command_exits_2_on_a_bad_output(tmp_path, capsys):
    full = tmp_path / "full"
    full.mkdir()
    (full / "x.txt").write_text("x\n", encoding="utf-8")

    code = main(["demo", "--output", str(full), "--root", str(ROOT)])

    assert code == EXIT_INVALID
    assert capsys.readouterr().err.startswith("platform demo failed: ")


WITHOUT_NUMPY_OR_TORCH = """
import sys
sys.modules["numpy"] = None
sys.modules["torch"] = None
from ai_journey.platform_release_cli import main
sys.exit(main(["demo", "--output", sys.argv[1], "--root", sys.argv[2]]))
"""


def test_without_torch_the_demo_needs_only_the_standard_library(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            WITHOUT_NUMPY_OR_TORCH,
            str(tmp_path / "out"),
            str(ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[8] == TORCH_SKIP
    assert lines[-1].startswith("platform_demo passed=true ")
