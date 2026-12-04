"""The installed command of the Day 86 paged KV lab.

The lab needs no GPU, no numpy and no torch, so the entry point must load on
a host without them. There it must replay one figure of the paper, build the
sealed report of the pinned config and verify that report.
"""

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import paged_kv_cli

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-paged-kv"
GUIDE = ROOT / "docs/paged-kv-cache-lab.md"
PINNED = ROOT / "config/day-86-paged-kv.json"
# The report_sha256 seal of the report of the pinned config. The report has no
# host or time field, so each host gives the same seal.
PINNED_SHA256 = "886ac51944aacc8de3eff5d6d2714556ee073b985643cc56cb231ac2841b1814"
# A None entry in sys.modules makes every import of that name fail.
BLOCKED = ("numpy", "torch", "matplotlib", "triton")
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


def without_libraries(*argv):
    return subprocess.run(
        [sys.executable, "-c", WITHOUT, ",".join(BLOCKED), scripts()[COMMAND], *argv],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_console_script_resolves_to_the_paged_kv_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.paged_kv_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is paged_kv_cli.main
    assert paged_kv_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{simulate,waste,verify}" in usage


def test_console_script_replays_figure_6_without_numpy_or_torch():
    replayed = without_libraries("simulate", "--example", "figure-6")

    assert replayed.returncode == paged_kv_cli.EXIT_OK, replayed.stderr
    lines = replayed.stdout.splitlines()
    assert lines[0].startswith("example name=figure-6 block_size=4 ")
    assert lines[-2] == "sharing used_blocks=3 unshared_blocks=3"
    assert lines[-1].startswith("host machine=") and lines[-1].endswith(" timed=false")


def test_console_script_builds_and_verifies_the_pinned_report_without_numpy(
    tmp_path,
):
    report = tmp_path / "out" / "paged-kv.json"
    report.parent.mkdir()

    built = without_libraries("waste", "--config", str(PINNED), "--output", str(report))
    verified = without_libraries(
        "verify", "--report", str(report), "--config", str(PINNED)
    )

    counts = (
        "config=day-86-paged-kv examples=6 example_steps=79 runs=4 "
        "verified_sequences=1216/1216 preemptions=532 waste_rows=16 "
        f"{paged_kv_cli.BOUNDARY_LINE}"
    )
    assert built.returncode == paged_kv_cli.EXIT_OK, built.stderr
    lines = built.stdout.splitlines()
    assert lines[-2] == paged_kv_cli.BOUNDARY_LINE
    assert lines[-1] == f"paged_kv_report={PINNED_SHA256} {counts}"
    assert verified.returncode == paged_kv_cli.EXIT_OK, verified.stderr
    assert verified.stdout == f"verified_paged_kv={PINNED_SHA256} {counts}\n"


def test_the_guide_names_the_installed_command():
    assert (
        f"The parser uses the program name `{COMMAND}`. An installed wheel gives "
        "the same commands under that name."
    ) in flat(GUIDE)
