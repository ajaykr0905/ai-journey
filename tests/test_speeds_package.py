"""The installed command of the replica speeds lab.

The lab reads a recorded report and needs no GPU, no torch and no network,
so its entry point must load on a host without torch. The Day 87 modules
that it reuses import numpy, so numpy stays. There ``report --output`` must
build the sealed report of the pinned config with its pinned seal, and
``verify`` must accept that report.
"""

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import speeds_cli
from test_speeds_report import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-speeds"
PINNED = ROOT / "config/speeds.json"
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


def scripts():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]["scripts"]


def without_torch(*argv):
    return subprocess.run(
        [sys.executable, "-c", WITHOUT, ",".join(BLOCKED), scripts()[COMMAND], *argv],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_console_script_resolves_to_the_speeds_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.speeds_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is speeds_cli.main
    assert speeds_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{report,verify}" in usage


def test_console_script_builds_and_verifies_the_pinned_report_without_torch(
    tmp_path,
):
    report = tmp_path / "out" / "speeds.json"
    report.parent.mkdir()

    built = without_torch("report", "--config", str(PINNED), "--output", str(report))
    verified = without_torch("verify", "--config", str(PINNED), "--report", str(report))

    assert built.returncode == speeds_cli.EXIT_OK, built.stderr
    lines = built.stdout.splitlines()
    assert len(lines) == 25
    assert lines[-1] == (
        f"speeds={PINNED_SHA256} rows=12 requests=1000 policies=8 "
        "unstable_equal_splits=7 new_measurement=false"
    )
    assert verified.returncode == speeds_cli.EXIT_OK, verified.stderr
    assert verified.stdout == (
        f"verified_speeds={PINNED_SHA256} rows=12 requests=1000 policies=8 "
        "unstable_equal_splits=7\n"
    )


def test_the_guide_names_the_console_script_and_the_pinned_seal():
    text = " ".join(
        (ROOT / "docs/replica-speeds-lab.md").read_text(encoding="utf-8").split()
    )

    assert f"`{COMMAND}`" in text
    assert "An install of the package adds a console script of that name" in text
    assert f"`{PINNED_SHA256}`" in text
