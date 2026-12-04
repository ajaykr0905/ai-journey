"""The installed command of the Day 87 prefix cache lab.

The lab needs no GPU and no torch, so the entry point must load on a host
without torch, matplotlib or triton. There it must replay the example of the
vLLM design page, build the sealed report of the pinned config and verify
that report.
"""

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import prefix_cache_cli

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-prefix-cache"
GUIDE = ROOT / "docs/prefix-cache-disaggregation-lab.md"
PINNED = ROOT / "config/day-87-prefix-cache.json"
# The report_sha256 seal of the report of the pinned config. The report has no
# host or time field, so each host gives the same seal.
PINNED_SHA256 = "b1b9c10b51a54928d7dcb4dee41ce02ebbcc01a6103f996f966ded53781f7652"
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


def test_console_script_resolves_to_the_prefix_cache_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.prefix_cache_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is prefix_cache_cli.main
    assert prefix_cache_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{simulate,workload,disaggregate,verify}" in usage


def test_console_script_replays_the_design_page_without_torch():
    replayed = without_torch("simulate")

    assert replayed.returncode == prefix_cache_cli.EXIT_OK, replayed.stderr
    lines = replayed.stdout.splitlines()
    assert lines[-3].startswith("totals prompt_tokens=58 hit_tokens=20 ")
    assert lines[-3].endswith(" invariants=pass kv=cold-run-match")
    assert lines[-2] == f"page facts_matching=5/{len(prefix_cache_cli.PAGE_FACTS)}"
    assert lines[-1].startswith("host machine=") and lines[-1].endswith(" timed=false")


def test_console_script_builds_and_verifies_the_pinned_report_without_torch(
    tmp_path,
):
    report = tmp_path / "out" / "prefix-cache.json"
    report.parent.mkdir()

    built = without_torch(
        "disaggregate", "--config", str(PINNED), "--output", str(report)
    )
    verified = without_torch("verify", "--report", str(report), "--config", str(PINNED))

    counts = (
        "config=day-87-prefix-cache runs=18 cold_kv_matches=18/18 cells=18 "
        "verdicts_disaggregate_linkbound_colocate nvlink=9/0/9 infiniband=7/2/9 "
        "simulated_on_cpu=true vllm=false gpu=false timed=false"
    )
    assert built.returncode == prefix_cache_cli.EXIT_OK, built.stderr
    lines = built.stdout.splitlines()
    assert lines[-2] == prefix_cache_cli.MODEL_BOUNDARY
    assert lines[-1] == f"prefix_cache_report={PINNED_SHA256} {counts}"
    assert verified.returncode == prefix_cache_cli.EXIT_OK, verified.stderr
    assert verified.stdout == f"verified_prefix_cache={PINNED_SHA256} {counts}\n"


def test_the_guide_names_the_installed_command():
    assert (
        f"The parser uses the program name `{COMMAND}`. An installed wheel gives "
        "the same commands under that name."
    ) in flat(GUIDE)
