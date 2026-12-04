"""The installed command of the Day 84 FSDP sharding and ZeRO memory lab.

Only ``shard`` needs torch, so the entry point must load on a host without
torch. There ``model`` must print the declared memory model and write a
sealed report, ``verify`` must accept that report, and ``shard`` must stop
with exit code 3 before it writes anything.
"""

import importlib
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import fsdp_cli

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-fsdp"
PINNED = ROOT / "config/day-84-fsdp-model.json"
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
BOUNDARY = "gpu=false nccl=false memory_measured=false time_measured=false"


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


def test_console_script_resolves_to_the_fsdp_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.fsdp_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is fsdp_cli.main
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    # The parser keeps the program name of the lab branch, fsdp_cli.PROG.
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {fsdp_cli.PROG} ")
    assert "{model,shard,verify}" in usage


def test_console_script_models_and_verifies_without_torch(tmp_path):
    report = tmp_path / "out" / "model.json"

    modeled = without_torch("model", "--config", str(PINNED), "--output", str(report))
    verified = without_torch("verify", "--report", str(report), "--config", str(PINNED))

    assert modeled.returncode == fsdp_cli.EXIT_OK, modeled.stderr
    lines = modeled.stdout.splitlines()
    for line in (
        "fsdp_memory size=7B world=8 ddp_gb=112.000 zero1_gb=38.500 "
        "zero2_gb=26.250 zero3_gb=14.000 zero3_padding=0",
        "fsdp_paper_check values=58 within_one_unit=58 exact=34 rounded=16 "
        "truncated=8 other=0",
        "fsdp_fit size=7B decision=FSDP replica_gb=112.000 device_gb=32.000 "
        "smallest_world=zero-1:32,zero-2:8,zero-3:8",
    ):
        assert line in lines, line
    sealed = re.fullmatch(
        r"fsdp_model=([0-9a-f]{64}) label=declared_model load_before=\S+ "
        rf"load_after=\S+ {BOUNDARY}",
        lines[-1],
    )
    assert sealed is not None, lines[-1]
    assert verified.returncode == fsdp_cli.EXIT_OK, verified.stderr
    assert verified.stdout.startswith(f"verified_fsdp_model={sealed.group(1)} ")
    assert verified.stdout.rstrip().endswith(BOUNDARY)


def test_console_script_shard_stops_without_torch_and_writes_nothing(tmp_path):
    output = tmp_path / "new" / "shard.json"

    sharded = without_torch("shard", "--config", str(PINNED), "--output", str(output))

    assert sharded.returncode == fsdp_cli.EXIT_UNAVAILABLE, sharded.stderr
    assert sharded.stdout == ""
    assert sharded.stderr == "fsdp shard unavailable: torch is not installed\n"
    assert not output.parent.exists()
