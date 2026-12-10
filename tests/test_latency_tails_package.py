"""The installed command of the latency tails lab.

The lab reads a recorded report and needs no GPU, no torch and no network,
so its entry point must load on a host without torch. The Day 87 modules
that it reuses import numpy, so numpy stays. There
``report --output`` must build the sealed report of the pinned config with
its pinned seal, and ``verify`` must accept that report.
"""

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import latency_tails_cli

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-latency-tails"
PINNED = ROOT / "config/latency-tails.json"
# The report seal of the pinned config: the report_sha256 field, the SHA-256
# of the canonical JSON of the report without that field.
PINNED_SHA256 = "fe59ace3705e75484c23481c6d23ec804d1c130b69da62c7420d5c5f2359cff4"
# A None entry in sys.modules makes every import of that name fail.
BLOCKED = ("torch", "matplotlib", "triton")
WITHOUT = """
import importlib
import sys
for name in sys.argv[1].split(","):
    sys.modules[name] = None
module, attribute = sys.argv[2].split(":")
sys.exit(getattr(importlib.import_module(module), attribute)(sys.argv[3:]))
"""
SUMMARY = "sides=6 tails=72 maximum=18 no_interval=54"


def scripts():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]["scripts"]


def without_heavy_modules(*argv):
    return subprocess.run(
        [sys.executable, "-c", WITHOUT, ",".join(BLOCKED), scripts()[COMMAND], *argv],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_console_script_resolves_to_the_latency_tails_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.latency_tails_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is latency_tails_cli.main
    assert latency_tails_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{report,plan,verify}" in usage


def test_console_script_builds_and_verifies_the_pinned_report_without_torch(
    tmp_path,
):
    report = tmp_path / "out" / "latency-tails.json"
    report.parent.mkdir()

    built = without_heavy_modules(
        "report", "--config", str(PINNED), "--output", str(report)
    )
    verified = without_heavy_modules(
        "verify", "--config", str(PINNED), "--report", str(report)
    )

    assert built.returncode == latency_tails_cli.EXIT_OK, built.stderr
    lines = built.stdout.splitlines()
    assert len(lines) == 20
    assert lines[-1] == (
        f"latency_tails={PINNED_SHA256} tails=72 maximum=18 no_interval=54 "
        "new_measurement=false"
    )
    assert verified.returncode == latency_tails_cli.EXIT_OK, verified.stderr
    assert verified.stdout == f"verified_latency_tails={PINNED_SHA256} {SUMMARY}\n"


def test_console_script_prints_the_plan_without_torch():
    planned = without_heavy_modules("plan", "--config", str(PINNED))

    assert planned.returncode == latency_tails_cli.EXIT_OK, planned.stderr
    lines = planned.stdout.splitlines()
    assert len(lines) == 12
    assert "plan p99 level=0.95 below_maximum=100 with_interval=368 passes=46" in lines


def test_the_guide_names_the_console_script_and_the_pinned_seal():
    text = " ".join(
        (ROOT / "docs/latency-tails-lab.md").read_text(encoding="utf-8").split()
    )

    assert f"`{COMMAND}`" in text
    assert "An install of the package adds a console script of that name" in text
    assert f"`{PINNED_SHA256}`" in text
