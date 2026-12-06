"""Tests of the Day 89 radix cache command line and its exit codes."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey import radix_cache_cli
from ai_journey.radix_cache_cli import EXIT_INVALID, EXIT_OK, EXIT_REJECTED, main
from ai_journey.radix_cache_tree import RadixCacheError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/day-89-radix-cache.json"
DAY87 = ROOT / "config/day-87-prefix-cache.json"
LOADS = lambda: (1.0, 2.5, 3.25)  # noqa: E731
BLOCKED = ("torch", "matplotlib", "triton")
WITHOUT = """
import importlib
import sys
for name in sys.argv[1].split(","):
    sys.modules[name] = None
sys.exit(importlib.import_module("ai_journey.radix_cache_cli").main(sys.argv[2:]))
"""


def run(capsys, *argv):
    code = main(list(argv), load_average=LOADS)
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "report.json"
    assert main(["compare", "--config", str(CONFIG), "--output", str(path)]) == 0
    return path


def copied(tmp_path):
    shutil.copyfile(CONFIG, tmp_path / CONFIG.name)
    shutil.copyfile(DAY87, tmp_path / DAY87.name)
    return tmp_path / CONFIG.name


def test_simulate_prints_every_step_and_checks_the_stated_facts(capsys):
    code, lines, _ = run(capsys, "simulate")

    assert code == EXIT_OK and len(lines) == 20
    assert (
        lines[0]
        == "simulate example=radix-tree cache_tokens=22 insert_rule=finish steps=16"
    )
    assert lines[7].startswith(
        "step=7 op=admit request=r3 prompt_tokens=8 hit_tokens=6"
    )
    assert "splits=1-6|11-14 evicted=- tree=1-6@1{11-14{21-24}}" in lines[7]
    assert "evicted=21-24 tree=1-6@1{11-14} free=2" in lines[8]
    assert "evicted=11-14 tree=1-6@1 free=2" in lines[10]
    assert lines[17].startswith(
        "totals prompt_tokens=46 hit_tokens=25 hit_rate=0.543478"
    )
    assert lines[18] == "example facts_matching=5/5"
    assert lines[19].endswith("load_1m_5m_15m=1.00,2.50,3.25 timed=false")


def test_simulate_rejects_a_fact_that_does_not_hold(capsys, monkeypatch):
    facts = list(radix_cache_cli.EXAMPLE_FACTS)
    facts[3] = ("time 13: a fully cached prompt hits 9 of 10", 13, "hit_tokens", 10)
    monkeypatch.setattr(radix_cache_cli, "EXAMPLE_FACTS", tuple(facts))

    code, lines, _ = run(capsys, "simulate")
    assert code == EXIT_REJECTED
    assert lines[18] == (
        "example facts_matching=4/5 mismatch='time 13: a fully cached prompt hits 9 of 10'"
    )


def test_simulate_rejects_a_replay_that_breaks_a_check(capsys, monkeypatch):
    def broken():
        raise RadixCacheError("node 3: its count is not the number of its holders")

    monkeypatch.setattr(radix_cache_cli, "replay_example", broken)

    code, lines, err = run(capsys, "simulate")
    assert (code, lines) == (EXIT_REJECTED, [])
    assert "rejected: the example replay broke a check" in err


def test_compare_prints_the_cases_and_the_picked_rows(capsys):
    code, lines, _ = run(
        capsys,
        "compare",
        "--config",
        str(CONFIG),
        "--workload",
        "few-shot",
        "--cache-tokens",
        "4096",
    )

    assert code == EXIT_OK and len(lines) == 5 + 4 + 2
    assert lines[0] == (
        "case name=prefix-ends-inside-a-block block_size=4 cache_tokens=64 "
        "hit_tokens block-4=0,4 radix-finish=0,6 radix-prefill=0,6"
    )
    assert [line.split()[3] for line in lines[5:9]] == [
        "cache=block-16",
        "cache=block-64",
        "cache=radix-finish",
        "cache=radix-prefill",
    ]
    assert "hit_rate=0.689 saved_prefill_tokens=22384" in lines[5]
    assert lines[9] == radix_cache_cli.BOUNDARY
    assert lines[10].startswith("host machine=")


@pytest.mark.parametrize(
    "extra",
    (
        ("--cache-tokens", "1000"),
        ("--workload", "few-shot", "--output", "unused.json"),
    ),
)
def test_picks_outside_the_grid_and_picks_with_output_are_refused(capsys, extra):
    for command in ("compare", "schedule"):
        code, lines, err = run(capsys, command, "--config", str(CONFIG), *extra)
        assert (code, lines) == (EXIT_INVALID, [])
        assert "failed" in err


def test_schedule_prints_both_orders_the_theorem_and_the_starvation_case(capsys):
    code, lines, _ = run(
        capsys,
        "schedule",
        "--config",
        str(CONFIG),
        "--workload",
        "multi-turn-chat",
        "--cache-tokens",
        "4096",
    )

    assert code == EXIT_OK and len(lines) == 4 + 1 + 8 + 3
    assert "order=lspf hit_rate=0.748 computed_prefill_tokens=8250" in lines[1]
    assert "simulated_seconds=3.370" in lines[1] and "max_wait_steps=575" in lines[1]
    assert lines[4] == (
        "theorem requests=18 cache_tokens=30 edge_tokens_bound=192 fcfs_computed=408 "
        "lspf_computed=192 lspf_reaches_bound=true"
    )
    assert lines[12].startswith(
        "starvation hot_requests=16 order=lspf cold_wait_steps=64"
    )
    assert lines[13] == (
        "costs prefill_microseconds_per_token=50 decode_microseconds_per_token=500 "
        "status=declared"
    )
    assert lines[14] == radix_cache_cli.TIME_BOUNDARY


def test_both_output_commands_write_the_same_verified_report(capsys, written, tmp_path):
    other = tmp_path / "schedule.json"
    code, lines, _ = run(
        capsys, "schedule", "--config", str(CONFIG), "--output", str(other)
    )

    assert code == EXIT_OK
    assert other.read_bytes() == written.read_bytes()
    report = json.loads(written.read_bytes())
    assert lines[-1].split()[0] == f"radix_cache_report={report['report_sha256']}"
    assert "cold_wait_fcfs=4,4,4,4 cold_wait_lspf=8,16,32,64" in lines[-1]


def test_verify_accepts_the_written_report_alone_and_against_its_files(capsys, written):
    code, lines, _ = run(capsys, "verify", "--report", str(written))
    assert code == EXIT_OK and lines[0].startswith("verified_radix_cache=")

    code, lines, _ = run(
        capsys, "verify", "--report", str(written), "--config", str(CONFIG)
    )
    assert code == EXIT_OK and "compare_runs=36 cold_kv_matches=36/36" in lines[0]


def test_verify_rejects_a_changed_report_and_refuses_unreadable_input(
    capsys, written, tmp_path
):
    changed = tmp_path / "changed.json"
    changed.write_bytes(written.read_bytes().replace(b'"timed":false', b'"timed":true'))
    code, _, err = run(capsys, "verify", "--report", str(changed))
    assert code == EXIT_REJECTED and "rejected" in err

    code, _, err = run(capsys, "verify", "--report", str(tmp_path / "none.json"))
    assert code == EXIT_INVALID and "failed" in err


def test_verify_against_a_changed_day_87_file_is_refused(capsys, written, tmp_path):
    config = copied(tmp_path)
    raw = json.loads((tmp_path / DAY87.name).read_text(encoding="utf-8"))
    raw["cache"]["seed"] = 88
    (tmp_path / DAY87.name).write_text(json.dumps(raw), encoding="utf-8")

    code, _, err = run(
        capsys, "verify", "--report", str(written), "--config", str(config)
    )
    assert code == EXIT_INVALID and "day-87-prefix-cache.json changed" in err


@pytest.mark.parametrize("target", ("config", "day87", "directory"))
def test_output_never_replaces_the_config_or_the_day_87_file(capsys, tmp_path, target):
    config = copied(tmp_path)
    output = {
        "config": config,
        "day87": tmp_path / DAY87.name,
        "directory": tmp_path,
    }[target]
    before = {path.name: path.read_bytes() for path in tmp_path.glob("*.json")}

    code, _, err = run(
        capsys, "compare", "--config", str(config), "--output", str(output)
    )
    assert code == EXIT_INVALID and "failed" in err
    assert {path.name: path.read_bytes() for path in tmp_path.glob("*.json")} == before


def test_a_build_that_breaks_a_check_is_rejected(capsys, monkeypatch, tmp_path):
    def broken(config, reference):
        raise RadixCacheError("node 9 was used after its parent")

    monkeypatch.setattr(radix_cache_cli, "build_report", broken)
    output = tmp_path / "report.json"

    code, _, err = run(
        capsys, "compare", "--config", str(CONFIG), "--output", str(output)
    )
    assert code == EXIT_REJECTED and "broke a check" in err
    assert not output.exists()


def test_usage_errors_exit_2_and_abbreviations_are_refused(capsys):
    for argv in ([], ["serve"], ["comp", "--config", str(CONFIG)]):
        with pytest.raises(SystemExit) as error:
            main(argv)
        assert error.value.code == 2
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {radix_cache_cli.PROG} ")
    assert "{simulate,compare,schedule,verify}" in usage


def test_the_command_runs_and_verifies_without_torch(written):
    def without(*argv):
        return subprocess.run(
            [sys.executable, "-c", WITHOUT, ",".join(BLOCKED), *argv],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        )

    replayed = without("simulate")
    verified = without("verify", "--report", str(written), "--config", str(CONFIG))

    assert replayed.returncode == EXIT_OK, replayed.stderr
    assert replayed.stdout.splitlines()[-2] == "example facts_matching=5/5"
    assert verified.returncode == EXIT_OK, verified.stderr
    assert verified.stdout.startswith("verified_radix_cache=")
