"""The installed command of the open-loop arrivals lab.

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

from ai_journey import arrivals_cli

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-arrivals"
PINNED = ROOT / "config/arrivals.json"
# The report seal of the pinned config: the report_sha256 field, the SHA-256
# of the canonical JSON of the report without that field.
PINNED_SHA256 = "502af04cf3ec15e31ba710b8ae578d79a02377917aff87aed311067c4abce85f"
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


def test_console_script_resolves_to_the_arrivals_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.arrivals_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is arrivals_cli.main
    assert arrivals_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{report,verify}" in usage


def test_console_script_builds_and_verifies_the_pinned_report_without_torch(
    tmp_path,
):
    report = tmp_path / "out" / "arrivals.json"
    report.parent.mkdir()

    built = without_torch("report", "--config", str(PINNED), "--output", str(report))
    verified = without_torch("verify", "--config", str(PINNED), "--report", str(report))

    assert built.returncode == arrivals_cli.EXIT_OK, built.stderr
    lines = built.stdout.splitlines()
    assert len(lines) == 13
    assert lines[-1] == (
        f"arrivals={PINNED_SHA256} loads=4 requests=400 steady_loads=3 "
        "new_measurement=false"
    )
    assert verified.returncode == arrivals_cli.EXIT_OK, verified.stderr
    assert verified.stdout == (
        f"verified_arrivals={PINNED_SHA256} loads=4 requests=400 steady_loads=3\n"
    )


def test_the_guide_names_the_console_script_and_the_pinned_seal():
    text = " ".join(
        (ROOT / "docs/open-loop-arrivals-lab.md").read_text(encoding="utf-8").split()
    )

    assert f"`{COMMAND}`" in text
    assert "An install of the package adds a console script of that name" in text
    assert f"`{PINNED_SHA256}`" in text
