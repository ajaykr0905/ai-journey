"""The installed command of the Day 86 paged attention lab.

Only ``run`` needs torch, and it imports torch when it makes its runtime, so
the entry point must load on a host without torch. There ``run`` must stop
with exit code 3 before it writes anything. ``verify`` never imports torch,
so the installed command also checks the recorded report there.
"""

import importlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import metal_paged_cli
from test_gpu_ceiling_recorded import RECORDED_REPORT_JSON as CEILING_JSON
from test_metal_paged_recorded import RECORDED_CONFIG, RECORDED_REPORT_JSON, recorded

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-metal-paged"
GUIDE = ROOT / "docs/metal-paged-attention-lab.md"
PINNED = ROOT / "config/day-86-metal-paged.json"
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


def test_console_script_resolves_to_the_metal_paged_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.metal_paged_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is metal_paged_cli.main
    assert metal_paged_cli.PROG == COMMAND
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
    config.write_text(json.dumps(RECORDED_CONFIG) + "\n", encoding="ascii")

    usage = without_torch("--help")
    verified = without_torch("verify", "--report", str(report), "--config", str(config))

    assert usage.returncode == 0, usage.stderr
    assert usage.stdout.startswith(f"usage: {COMMAND} ")
    assert verified.returncode == metal_paged_cli.EXIT_OK, verified.stderr
    assert verified.stdout.startswith(
        f"verified_metal_paged_measurement={recorded()['report_sha256']} "
    )
    assert verified.stdout.rstrip().endswith(metal_paged_cli.CLAIMS)


def test_console_script_run_stops_without_torch_and_writes_nothing(tmp_path):
    ceilings = tmp_path / "gpu-ceilings.json"
    ceilings.write_text(CEILING_JSON + "\n", encoding="ascii")
    output = tmp_path / "new" / "metal-paged.json"

    ran = without_torch(
        "run",
        "--config",
        str(PINNED),
        "--ceilings",
        str(ceilings),
        "--output",
        str(output),
    )

    assert ran.returncode == metal_paged_cli.EXIT_UNAVAILABLE, ran.stderr
    assert ran.stdout == ""
    assert ran.stderr.startswith("metal-paged run unavailable: ")
    assert not output.parent.exists()


def test_the_guide_names_the_installed_command():
    assert (
        f"The parser uses the program name `{COMMAND}`. An installed wheel gives "
        "the same commands under that name."
    ) in flat(GUIDE)
