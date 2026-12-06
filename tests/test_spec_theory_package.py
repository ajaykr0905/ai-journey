"""The installed command of the Day 88 speculative decoding theory lab.

The lab needs no GPU, no torch and no network, so the entry point must load
on a host without torch. There ``tables``, ``prove`` and ``cost`` must print
their lines, ``cost --output`` must build the sealed report of the pinned
config with its pinned seal, and ``verify`` must accept that report.
"""

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import spec_theory_cli
from ai_journey.spec_theory_sampling import PROOF_CHECKS
from test_spec_theory_cli import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-spec-theory"
PINNED = ROOT / "config/day-88-spec-theory.json"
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
SUMMARY = (
    "config=day-88-spec-theory gain_cells=54 table_4_point=9/12 "
    "table_4_range=12/12 simulation_cells=27 sampling_cases=8 cost_rows=32 "
    f"{spec_theory_cli.BOUNDARY_LINE}"
)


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


def test_console_script_resolves_to_the_spec_theory_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.spec_theory_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is spec_theory_cli.main
    assert spec_theory_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{tables,prove,cost,verify}" in usage


def test_console_script_prints_the_tables_and_the_proofs_without_torch():
    tables = without_torch("tables", "--config", str(PINNED))
    proofs = without_torch("prove", "--config", str(PINNED))

    assert tables.returncode == spec_theory_cli.EXIT_OK, tables.stderr
    lines = tables.stdout.splitlines()
    assert lines[0] == (
        "tables config=day-88-spec-theory alphas=9 draft_costs=6 "
        "draft_tokens=1,2,3,4,5,6,7,8"
    )
    assert lines[-1].startswith("host machine=")
    assert lines[-1].endswith(" timed=false")
    assert proofs.returncode == spec_theory_cli.EXIT_OK, proofs.stderr
    cases = [line for line in proofs.stdout.splitlines() if line.startswith("prove ")]
    checks = " ".join(f"{name}=true" for name in PROOF_CHECKS)
    assert len(cases) == 8
    assert all(line.endswith(f" {checks}") for line in cases), cases


def test_console_script_builds_and_verifies_the_pinned_report_without_torch(
    tmp_path,
):
    report = tmp_path / "out" / "spec-theory.json"
    report.parent.mkdir()

    built = without_torch("cost", "--config", str(PINNED), "--output", str(report))
    verified = without_torch("verify", "--report", str(report), "--config", str(PINNED))

    assert built.returncode == spec_theory_cli.EXIT_OK, built.stderr
    lines = built.stdout.splitlines()
    assert lines[-3] == spec_theory_cli.BOUNDARY_LINE
    assert lines[-2].startswith("host machine=")
    assert lines[-1] == f"spec_theory_report={PINNED_SHA256} {SUMMARY}"
    assert verified.returncode == spec_theory_cli.EXIT_OK, verified.stderr
    assert verified.stdout == f"verified_spec_theory={PINNED_SHA256} {SUMMARY}\n"
