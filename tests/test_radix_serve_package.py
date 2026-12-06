"""The installed command of the Day 89 radix prefix reuse lab.

Only ``run`` needs torch, and it checks for torch before it reads the config,
so the entry point must load on a host without torch. There ``run`` must
stop with exit code 3 before it writes anything. ``verify`` never imports
torch, so the installed command also checks the recorded report there.
"""

import importlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import radix_serve_cli
from test_radix_serve_recorded import (
    RECORDED_REPORT_JSON,
    RECORDED_SHA256,
    recorded_mapping,
)

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-radix-serve"
PINNED = ROOT / "config/day-89-radix-serve.json"
# The load averages that the recorded run printed before and after it.
RECORDED_LOAD_BEFORE = "3.97,4.99,4.33"
RECORDED_LOAD_AFTER = "4.13,5.01,4.34"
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


def test_console_script_resolves_to_the_radix_serve_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.radix_serve_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is radix_serve_cli.main
    assert radix_serve_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{run,verify}" in usage


def test_console_script_loads_and_verifies_without_torch(tmp_path):
    report = tmp_path / "recorded.json"
    config = tmp_path / "recorded-config.json"
    report.write_text(RECORDED_REPORT_JSON + "\n", encoding="ascii")
    config.write_text(json.dumps(recorded_mapping()) + "\n", encoding="ascii")

    usage = without_torch("--help")
    verified = without_torch("verify", "--report", str(report), "--config", str(config))

    assert usage.returncode == 0, usage.stderr
    assert usage.stdout.startswith(f"usage: {COMMAND} ")
    assert verified.returncode == radix_serve_cli.EXIT_OK, verified.stderr
    assert verified.stdout == (
        f"verified_radix_serve_measurement={RECORDED_SHA256} devices=cpu,mps "
        "skipped=none timed_passes=72 checked_passes=96 checked_sequences=384 "
        "mismatched_sequences=0 scope=local_engine_this_host "
        f"load_before={RECORDED_LOAD_BEFORE} load_after={RECORDED_LOAD_AFTER} "
        f"{radix_serve_cli.CLAIMS}\n"
    )


def test_console_script_run_stops_without_torch_and_writes_nothing(tmp_path):
    output = tmp_path / "new" / "radix-serve.json"

    ran = without_torch(
        "run", "--config", str(PINNED), "--output", str(output), "--require-mps"
    )

    assert ran.returncode == radix_serve_cli.EXIT_UNAVAILABLE, ran.stderr
    assert ran.stdout == ""
    assert ran.stderr == (
        "radix-serve run unavailable: the CPU side cannot run: torch_not_importable\n"
    )
    assert not output.parent.exists()


def test_the_guide_names_the_console_script():
    text = " ".join(
        (ROOT / "docs/radix-serve-lab.md").read_text(encoding="utf-8").split()
    )

    assert f"`{COMMAND}`" in text
    assert "An install of the package adds a console script of that name" in text
