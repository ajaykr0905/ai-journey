"""The installed command of the Day 89 radix cache scheduling lab.

The lab needs no GPU, no torch and no network, so the entry point must load
on a host without torch. There ``simulate`` must replay the worked example,
``schedule --output`` must build the sealed report of the pinned config with
its pinned seal, and ``verify`` must accept that report.
"""

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import radix_cache_cli

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-radix-cache"
PINNED = ROOT / "config/day-89-radix-cache.json"
# The report seal of the pinned config: the report_sha256 field, the SHA-256
# of the canonical JSON of the report without that field.
PINNED_SHA256 = "479c37aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fab336f0374"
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
    "config=day-89-radix-cache compare_runs=36 cold_kv_matches=36/36 "
    "schedule_runs=36 theorem_lspf_bound=true cold_wait_fcfs=4,4,4,4 "
    "cold_wait_lspf=8,16,32,64 simulated_on_cpu=true sglang=false vllm=false "
    "gpu=false timed=false"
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


def test_console_script_resolves_to_the_radix_cache_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.radix_cache_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is radix_cache_cli.main
    assert radix_cache_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{simulate,compare,schedule,verify}" in usage


def test_console_script_replays_the_worked_example_without_torch():
    replay = without_torch("simulate")

    assert replay.returncode == radix_cache_cli.EXIT_OK, replay.stderr
    lines = replay.stdout.splitlines()
    assert lines[0] == (
        "simulate example=radix-tree cache_tokens=22 insert_rule=finish steps=16"
    )
    assert len(lines) == 20
    assert lines[-3].startswith("totals prompt_tokens=46 hit_tokens=25 ")
    assert lines[-3].endswith(" invariants=pass kv=cold-run-match")
    assert lines[-2] == "example facts_matching=5/5"
    assert lines[-1].startswith("host machine=")
    assert lines[-1].endswith(" timed=false")


def test_console_script_builds_and_verifies_the_pinned_report_without_torch(
    tmp_path,
):
    report = tmp_path / "out" / "radix-cache.json"
    report.parent.mkdir()

    built = without_torch("schedule", "--config", str(PINNED), "--output", str(report))
    verified = without_torch("verify", "--report", str(report), "--config", str(PINNED))

    assert built.returncode == radix_cache_cli.EXIT_OK, built.stderr
    lines = built.stdout.splitlines()
    assert lines[-3] == radix_cache_cli.TIME_BOUNDARY
    assert lines[-2].startswith("host machine=")
    assert lines[-1] == f"radix_cache_report={PINNED_SHA256} {SUMMARY}"
    assert verified.returncode == radix_cache_cli.EXIT_OK, verified.stderr
    assert verified.stdout == f"verified_radix_cache={PINNED_SHA256} {SUMMARY}\n"


def test_the_guide_names_the_console_script_and_the_pinned_seal():
    text = " ".join(
        (ROOT / "docs/radix-cache-scheduling-lab.md")
        .read_text(encoding="utf-8")
        .split()
    )

    assert f"`{COMMAND}`" in text
    assert "An install of the package adds a console script of that name" in text
    assert f"`{PINNED_SHA256}`" in text
