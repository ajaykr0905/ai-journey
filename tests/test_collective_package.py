"""The installed command of the Day 83 collective model lab.

The lab needs NumPy only, so the entry point must load on a host without
torch, matplotlib or triton. There it must simulate one schedule, build the
sealed report of the pinned config and verify that report.
"""

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import collective_cli

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-collective"
GUIDE = ROOT / "docs/collective-allreduce-lab.md"
PINNED = ROOT / "config/day-83-collective-model.json"
# The report_sha256 seal of the pinned config's report, as the guide states it.
PINNED_SHA256 = "7cfd094964271a06e09ea1f553aa47d45d1213517cd3ea24b205fb640820e7ca"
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


def flat(path):
    return " ".join(path.read_text(encoding="utf-8").split())


def without_torch(*argv):
    return subprocess.run(
        [sys.executable, "-c", WITHOUT, ",".join(BLOCKED), scripts()[COMMAND], *argv],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_console_script_resolves_to_the_collective_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.collective_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is collective_cli.main
    assert collective_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{simulate,model,verify}" in usage


def test_console_script_simulates_a_ring_without_torch():
    simulated = without_torch(
        "simulate", "--algorithm", "ring", "--ranks", "4", "--elements", "10"
    )

    assert simulated.returncode == collective_cli.EXIT_OK, simulated.stderr
    lines = simulated.stdout.splitlines()
    assert lines[0] == (
        "simulate algorithm=ring ranks=4 elements=10 element_bytes=4 seed=83 "
        "chunks=0:3,3:6,6:8,8:10"
    )
    assert len([line for line in lines if line.startswith("step=")]) == 6
    assert "critical_bytes=72 " in lines[-3] and lines[-3].endswith("formula=match")
    assert lines[-2].startswith("check ranks_matching_sum=4/4 ")
    assert lines[-2].endswith(" numpy_sum=match")
    assert lines[-1].startswith("host machine=") and lines[-1].endswith(" timed=false")


def test_console_script_models_and_verifies_the_pinned_report_without_torch(
    tmp_path,
):
    report = tmp_path / "out" / "collective.json"

    modeled = without_torch("model", "--config", str(PINNED), "--output", str(report))
    verified = without_torch("verify", "--report", str(report), "--config", str(PINNED))

    assert modeled.returncode == collective_cli.EXIT_OK, modeled.stderr
    counts = (
        "config=day-83-collective-model numpy_sum=315/315 formulas=315/315 "
        f"placements=10 predictions=630 {collective_cli.BOUNDARY_LINE}"
    )
    lines = modeled.stdout.splitlines()
    assert lines[-2] == collective_cli.BOUNDARY_LINE
    assert lines[-1] == f"collective_report={PINNED_SHA256} {counts}"
    assert verified.returncode == collective_cli.EXIT_OK, verified.stderr
    assert verified.stdout == f"verified_collective={PINNED_SHA256} {counts}\n"
    assert f"`{PINNED_SHA256}`" in GUIDE.read_text(encoding="utf-8")


def test_the_guide_names_the_installed_command():
    assert (
        f"The parser uses the program name `{COMMAND}`. An installed wheel gives "
        "the same commands under that name."
    ) in flat(GUIDE)
