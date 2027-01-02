"""The installed command of the hedged requests lab.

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

from ai_journey import hedge_cli
from test_hedge_report import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-hedge"
PINNED = ROOT / "config/hedge.json"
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


def test_console_script_resolves_to_the_hedge_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.hedge_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is hedge_cli.main
    assert hedge_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{report,verify}" in usage


def test_console_script_builds_and_verifies_the_pinned_report_without_torch(
    tmp_path,
):
    report = tmp_path / "out" / "hedge.json"
    report.parent.mkdir()

    built = without_torch("report", "--config", str(PINNED), "--output", str(report))
    verified = without_torch("verify", "--config", str(PINNED), "--report", str(report))

    assert built.returncode == hedge_cli.EXIT_OK, built.stderr
    lines = built.stdout.splitlines()
    assert len(lines) == 13
    assert lines[-1] == (
        f"hedge={PINNED_SHA256} rows=12 requests=1000 delays=3 modes=2 "
        "new_measurement=false"
    )
    assert verified.returncode == hedge_cli.EXIT_OK, verified.stderr
    assert verified.stdout == (
        f"verified_hedge={PINNED_SHA256} rows=12 requests=1000 delays=3 " "modes=2\n"
    )


def test_the_guide_names_the_console_script_and_the_pinned_seal():
    text = " ".join(
        (ROOT / "docs/hedged-requests-lab.md").read_text(encoding="utf-8").split()
    )

    assert f"`{COMMAND}`" in text
    assert "An install of the package adds a console script of that name" in text
    assert f"`{PINNED_SHA256}`" in text
