"""The installed command of the Day 84 DDP gradient bucketing lab.

Only ``run`` needs torch, and it imports torch when it checks for gloo, so
the entry point must load on a host without torch. There ``simulate`` must
print the bucket layouts of the pinned config, ``verify`` must check the
recorded report, and ``run`` must stop with exit code 3 before it writes
anything.
"""

import importlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import ddp_bucket_cli
from ai_journey.ddp_bucket_config import load_config
from test_ddp_bucket_recorded import (
    RECORDED_CONFIG,
    RECORDED_REPORT_JSON,
    RECORDED_SHA256,
)

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-ddp-bucket"
GUIDE = ROOT / "docs/ddp-gradient-bucketing-lab.md"
PINNED = ROOT / "config/day-84-ddp-bucketing.json"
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


def test_console_script_resolves_to_the_ddp_bucket_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == "ai_journey.ddp_bucket_cli:main"
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is ddp_bucket_cli.main
    assert ddp_bucket_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{simulate,run,verify}" in usage


def test_console_script_simulates_the_pinned_buckets_without_torch():
    simulated = without_torch(
        "simulate", "--config", str(PINNED), "--model", "mlp", "--bucket-cap-mb", "1"
    )

    assert simulated.returncode == ddp_bucket_cli.EXIT_OK, simulated.stderr
    lines = simulated.stdout.splitlines()
    assert lines == ddp_bucket_cli.simulate_lines(
        load_config(PINNED), "mlp", [1], False
    )
    assert lines[0].startswith("simulate model=mlp cap=1 bucket_bytes_cap=1048576 ")
    assert [line.split()[3] for line in lines if " rebuilt " in line] == [
        "bytes=1066048",
        "bytes=4198400",
        "bytes=1052672",
    ]


def test_console_script_verifies_the_recorded_report_without_torch(tmp_path):
    report = tmp_path / "recorded.json"
    config = tmp_path / "recorded-config.json"
    report.write_text(RECORDED_REPORT_JSON + "\n", encoding="ascii")
    config.write_text(json.dumps(RECORDED_CONFIG) + "\n", encoding="ascii")

    usage = without_torch("--help")
    verified = without_torch("verify", "--report", str(report), "--config", str(config))

    assert usage.returncode == 0, usage.stderr
    assert usage.stdout.startswith(f"usage: {COMMAND} ")
    assert verified.returncode == ddp_bucket_cli.EXIT_OK, verified.stderr
    assert verified.stdout.startswith(
        f"verified_ddp_bucket_measurement={RECORDED_SHA256} check_exact=12/12 "
    )
    assert verified.stdout.rstrip().endswith(ddp_bucket_cli.CLAIMS)


def test_console_script_run_stops_without_torch_and_writes_nothing(tmp_path):
    output = tmp_path / "new" / "ddp-bucketing.json"

    ran = without_torch("run", "--config", str(PINNED), "--output", str(output))

    assert ran.returncode == ddp_bucket_cli.EXIT_UNAVAILABLE, ran.stderr
    assert ran.stdout == ""
    assert ran.stderr == "ddp-bucket run unavailable: torch is not installed\n"
    assert not output.parent.exists()


def test_the_guide_names_the_installed_command():
    assert (
        f"The parser uses the program name `{COMMAND}`. An installed wheel gives "
        "the same commands under that name."
    ) in flat(GUIDE)
