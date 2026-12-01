"""The installed command of the Day 83 gloo all-reduce lab.

Only ``run`` needs torch, and it imports torch when it checks for gloo, so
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

from ai_journey import gloo_cli
from test_gloo_recorded import RECORDED_REPORT_JSON, RECORDED_SHA256, recorded_config

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-gloo"
GUIDE = ROOT / "docs/gloo-allreduce-lab.md"
PINNED = ROOT / "config/day-83-gloo-allreduce.json"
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


def test_console_script_resolves_to_the_gloo_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.gloo_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is gloo_cli.main
    assert gloo_cli.PROG == COMMAND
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
    config.write_text(
        json.dumps(recorded_config().to_mapping()) + "\n", encoding="ascii"
    )

    usage = without_torch("--help")
    verified = without_torch("verify", "--report", str(report), "--config", str(config))

    assert usage.returncode == 0, usage.stderr
    assert usage.stdout.startswith(f"usage: {COMMAND} ")
    assert verified.returncode == gloo_cli.EXIT_OK, verified.stderr
    assert verified.stdout.startswith(
        f"verified_gloo_allreduce_measurement={RECORDED_SHA256} worlds=2,4 sizes=6 "
        "timed_samples=180 checked_results=252 mismatched_results=0 "
        "scope=cpu_gloo_loopback_this_host "
    )
    assert verified.stdout.rstrip().endswith(gloo_cli.CLAIMS)


def test_console_script_run_stops_without_torch_and_writes_nothing(tmp_path):
    output = tmp_path / "new" / "gloo.json"

    ran = without_torch("run", "--config", str(PINNED), "--output", str(output))

    assert ran.returncode == gloo_cli.EXIT_UNAVAILABLE, ran.stderr
    assert ran.stdout == ""
    assert ran.stderr == "gloo-allreduce run unavailable: torch is not installed\n"
    assert not output.parent.exists()


def test_the_guide_names_the_installed_command():
    assert (
        f"The parser uses the program name `{COMMAND}`. An installed wheel gives "
        "the same commands under that name."
    ) in flat(GUIDE)
