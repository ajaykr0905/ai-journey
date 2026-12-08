"""The command of the Day 90 ledger: its name, its help and a run without torch.

The ledger needs no GPU, no torch, no numpy and no network, so its entry
point must load on a host without them. There ``ledger`` must build the
sealed report of the pinned config with its pinned seal, and ``verify``
must accept that report. The Day 90 release adds the console script to
pyproject.toml. Before that commit, the entry test skips.
"""

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import retro_cli

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-retro"
ENTRY = "ai_journey.retro_cli:main"
PINNED = ROOT / "config/day-90-retrospective.json"
# The report seal of the pinned config: the report_sha256 field, the SHA-256
# of the canonical JSON of the report without that field.
PINNED_SHA256 = "351f9c988b236763a32c77e38997f1355cd74234c927c3a0ed8f7bf850f7bf82"
# A None entry in sys.modules makes every import of that name fail.
BLOCKED = ("torch", "numpy", "matplotlib", "triton")
WITHOUT = """
import importlib
import sys
for name in sys.argv[1].split(","):
    sys.modules[name] = None
module, attribute = sys.argv[2].split(":")
sys.exit(getattr(importlib.import_module(module), attribute)(sys.argv[3:]))
"""


def without_heavy_modules(*argv):
    return subprocess.run(
        [sys.executable, "-c", WITHOUT, ",".join(BLOCKED), ENTRY, *map(str, argv)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_the_command_name_and_its_help(capsys):
    assert retro_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        retro_cli.main(["--help"])

    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{ledger,verify}" in usage


def test_the_console_script_entry_once_the_parent_adds_it():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    scripts = tomllib.loads(text)["project"]["scripts"]
    if COMMAND not in scripts:
        pytest.skip(
            "pyproject.toml has no ai-journey-retro entry yet: the parent branch "
            "adds the console script"
        )
    assert scripts[COMMAND] == ENTRY


def test_the_pinned_ledger_runs_and_verifies_without_torch_or_numpy(tmp_path):
    output = tmp_path / "ledger.json"
    built = without_heavy_modules("ledger", "--config", PINNED, "--output", output)

    assert built.returncode == retro_cli.EXIT_OK, built.stderr
    lines = built.stdout.splitlines()
    assert lines[-1] == f"retro_ledger={PINNED_SHA256}"
    assert all(len(line) <= retro_cli.MAX_LINE for line in lines)
    checked = without_heavy_modules("verify", "--report", output, "--config", PINNED)
    assert checked.returncode == retro_cli.EXIT_OK, checked.stderr
    assert checked.stdout.splitlines() == [
        *lines[:-1],
        f"retro_verified={PINNED_SHA256}",
    ]


def test_the_guide_names_the_console_script_of_the_release():
    text = " ".join(
        (ROOT / "docs/retrospective-90-days.md").read_text(encoding="utf-8").split()
    )

    assert f"`{COMMAND}`" in text
    assert "The Day 90 release adds that console script to pyproject.toml." in text
