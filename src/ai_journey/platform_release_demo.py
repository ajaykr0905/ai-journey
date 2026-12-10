"""A short demo of the serving, recovery and telemetry parts of the platform.

``run_demo`` uses only the standard library and numpy, and it runs in some
seconds on a laptop CPU:

1. The Day 70 serving lab starts a supervised HTTP server on 127.0.0.1 and
   sends 48 requests. The supervisor kills the server with SIGKILL during
   the load and starts it again. The demo verifies the stored run.
2. The Day 70 worker lab kills a worker during its work and resumes it from
   its checkpoint. The demo verifies that run too.
3. The Day 73 telemetry commands export Prometheus metrics and rules, an
   OpenTelemetry trace file and a Grafana dashboard from the two run
   directories. The demo verifies each export.

When torch is importable, the demo also runs the tiny CPU config of the
Day 89 radix prefix reuse lab, as CI does, and prints its summary line.
Without torch, it prints why it skipped that run.

Each component runs through its own command-line ``main`` in this process,
so the demo runs the same code as the installed console scripts. The inputs
come from the checkout that ``root`` names.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from . import recovery_cli, serving_recovery_cli, telemetry_metrics_cli
from . import telemetry_traces_cli
from .platform_release_audit import check_output_directory
from .platform_release_io import PlatformReleaseVerificationError, require

SOURCE = "data/day-19-demo-names.txt"
SERVING_CONFIG = "config/day-70-serving-recovery.json"
WORKER_CONFIG = "config/day-70-worker-recovery.json"
METRICS_CONFIG = "config/day-73-telemetry-metrics.json"
TRACES_CONFIG = "config/day-73-telemetry-traces.json"
RADIX_SERVE_CONFIG = "config/day-90-demo-radix-serve.json"
INPUTS = (
    SOURCE,
    SERVING_CONFIG,
    WORKER_CONFIG,
    METRICS_CONFIG,
    TRACES_CONFIG,
    RADIX_SERVE_CONFIG,
)
BOUNDARY = (
    "demo boundary: one CPU host and 127.0.0.1 only. No Prometheus server, "
    "OpenTelemetry collector or Grafana read these files."
)
TORCH_SKIP = "demo radix-serve: skipped, torch is not importable in this Python"


class DemoFailedError(PlatformReleaseVerificationError):
    """Raised when a component of the demo fails or its evidence does not verify."""


def _call(name: str, main: Callable[[Sequence[str]], int], argv: Sequence[str]):
    """Run one component main; return its JSON or text last stdout line."""

    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            code = main(list(argv))
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else 2
    lines = [line for line in buffer.getvalue().splitlines() if line.strip()]
    if code != 0:
        raise DemoFailedError(f"{name} exited with code {code}")
    if not lines:
        raise DemoFailedError(f"{name} printed no line")
    try:
        return json.loads(lines[-1])
    except ValueError:
        return lines[-1].strip()


def _same(name: str, run: dict, verified: dict) -> None:
    if verified.get("verified") is not True or (
        verified.get("report_sha256") != run.get("report_sha256")
    ):
        raise DemoFailedError(f"{name} did not verify the report of its run")


def radix_serve_line(
    output: Path,
    root: Path,
    *,
    find_spec: Callable[[str], object] = importlib.util.find_spec,
) -> str:
    """Run the tiny CPU radix prefix reuse config when torch is importable."""

    if find_spec("torch") is None:
        return TORCH_SKIP
    from . import radix_serve_cli

    config = str(root / RADIX_SERVE_CONFIG)
    report = str(output / "radix-serve.json")
    line = _call(
        "radix-serve run",
        radix_serve_cli.main,
        ["run", "--config", config, "--output", report],
    )
    _call(
        "radix-serve verify",
        radix_serve_cli.main,
        ["verify", "--report", report, "--config", config],
    )
    require(isinstance(line, str), "radix-serve printed no summary line")
    return f"demo radix-serve: {line}"


def run_demo(
    output: Path,
    *,
    root: Path,
    find_spec: Callable[[str], object] = importlib.util.find_spec,
    clock: Callable[[], float] = time.monotonic,
) -> list[str]:
    """Run the demo into a new output directory and return its lines."""

    start = clock()
    output, root = Path(os.path.abspath(output)), Path(os.path.abspath(root))
    for item in INPUTS:
        require((root / item).is_file(), f"the demo input {item} is not in {root}")
    check_output_directory(output, root)
    output.mkdir(parents=True, exist_ok=True)
    source = str(root / SOURCE)
    serving, worker = output / "serving", output / "worker"
    dirs = ["--serving-run-dir", str(serving), "--worker-run-dir", str(worker)]

    served = _call(
        "serving-recovery run",
        serving_recovery_cli.main,
        ["run", "--source", source, "--config", str(root / SERVING_CONFIG)]
        + ["--run-dir", str(serving)],
    )
    _same(
        "serving-recovery verify",
        served,
        _call(
            "serving-recovery verify",
            serving_recovery_cli.main,
            ["verify", "--run-dir", str(serving)],
        ),
    )
    worked = _call(
        "recovery run",
        recovery_cli.main,
        ["run", "--source", source, "--config", str(root / WORKER_CONFIG)]
        + ["--run-dir", str(worker)],
    )
    rechecked = _call(
        "recovery verify", recovery_cli.main, ["verify", "--run-dir", str(worker)]
    )
    if rechecked != worked:
        raise DemoFailedError("recovery verify did not read the report of its run")
    metrics_config = str(root / METRICS_CONFIG)
    metrics = _call(
        "telemetry-metrics export",
        telemetry_metrics_cli.main,
        ["export", "--config", metrics_config, *dirs]
        + ["--output-dir", str(output / "metrics")],
    )
    _same(
        "telemetry-metrics verify",
        metrics,
        _call(
            "telemetry-metrics verify",
            telemetry_metrics_cli.main,
            ["verify", "--output-dir", str(output / "metrics"), *dirs]
            + ["--config", metrics_config],
        ),
    )
    traces_config = str(root / TRACES_CONFIG)
    traces = _call(
        "telemetry-traces export",
        telemetry_traces_cli.main,
        ["export", "--config", traces_config, *dirs]
        + ["--output-dir", str(output / "traces")],
    )
    _same(
        "telemetry-traces verify",
        traces,
        _call(
            "telemetry-traces verify",
            telemetry_traces_cli.main,
            ["verify", "--report", str(output / "traces/report.json"), *dirs]
            + ["--config", traces_config],
        ),
    )
    dashboard = _call(
        "telemetry-traces dashboard",
        telemetry_traces_cli.main,
        ["dashboard", "--config", traces_config]
        + ["--output-dir", str(output / "dashboard")],
    )
    _same(
        "telemetry-traces dashboard verify",
        dashboard,
        _call(
            "telemetry-traces dashboard verify",
            telemetry_traces_cli.main,
            ["verify", "--report", str(output / "dashboard/report.json")]
            + ["--config", traces_config],
        ),
    )
    lines = _serving_lines(serving, served)
    lines.append(_worker_line(worked))
    lines.append(
        f"demo metrics: families={metrics['families']} series={metrics['series']} "
        f"samples={metrics['samples']} recording_rules={metrics['recording_rules']} "
        f"alerting_rules={metrics['alerting_rules']} "
        f"firing_alerts={len(metrics['firing_alerts'])}"
    )
    lines.append(f"demo traces: spans={traces['spans']} traces={len(traces['traces'])}")
    lines.append(
        f"demo dashboard: panels={dashboard['panels']} targets={dashboard['targets']}"
    )
    lines.append(
        "demo verified: serving=true worker=true metrics=true traces=true "
        "dashboard=true"
    )
    lines.append(radix_serve_line(output, root, find_spec=find_spec))
    lines.append(BOUNDARY)
    lines.append(f"platform_demo passed=true seconds={clock() - start:.2f}")
    return lines


def _serving_lines(run_dir: Path, receipt: dict) -> list[str]:
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    totals = report["reconciliation"]["totals"]
    outcomes = report["reconciliation"]["attempt_outcomes"]
    fault = report["fault"]
    summary = receipt["summary_ms"]
    failed = totals["attempts"] - outcomes["ok"]
    return [
        f"demo serving: requests={totals['requests']} "
        f"succeeded={totals['succeeded']} failed={totals['failed']} "
        f"attempts={totals['attempts']} failed_attempts={failed} "
        f"duplicate_executions={totals['duplicate_executions']}",
        f"demo fault: signal={fault['signal']} "
        f"after_acknowledged={fault['acknowledged_responses']} "
        f"server_lifetimes={len(report['experiment']['lifetimes'])}",
        f"demo recovery_ms: detection={summary['detection_latency_ms']} "
        f"restart={summary['restart_latency_ms']} "
        f"slo_recovery={summary['time_to_slo_recovery_ms']} "
        f"unavailability={summary['unavailability_ms']}",
    ]


def _worker_line(receipt: dict) -> str:
    loss = receipt["loss_assessment"]
    return (
        f"demo worker: work_items={receipt['experiment']['work_items']} "
        f"final_items={loss['final_items']} omitted={loss['omitted_items']} "
        f"duplicated_committed={loss['duplicated_committed_items']} "
        f"killed_exit_code={receipt['attempts']['failed_exit_code']}"
    )
