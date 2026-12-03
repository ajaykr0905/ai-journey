"""Tests of the Day 87 prefix cache command line and its exit codes."""

import json
import shutil
from pathlib import Path

import pytest

from ai_journey import prefix_cache_cli
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.prefix_cache_blocks import PrefixCacheError
from ai_journey.prefix_cache_cli import EXIT_INVALID, EXIT_OK, EXIT_REJECTED, main
from ai_journey.prefix_cache_report import seal_report

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/day-87-prefix-cache.json"
LOADS = lambda: (1.0, 2.5, 3.25)  # noqa: E731
REFERENCED = (
    "day-61-inference-plan.json",
    "day-82-triton-tc.json",
    "day-83-collective-model.json",
)


def run(capsys, *argv):
    code = main(list(argv), load_average=LOADS)
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "report.json"
    assert main(["disaggregate", "--config", str(CONFIG), "--output", str(path)]) == 0
    return path


def test_simulate_prints_every_stage_and_checks_the_page_facts(capsys):
    code, lines, _ = run(capsys, "simulate")

    assert code == EXIT_OK
    assert lines[0] == (
        "simulate example=vllm-design-page block_size=4 blocks=10 steps=8 from_page=6"
    )
    assert lines[6].startswith("step=6 from_page=true op=admit request=r2")
    assert "new_blocks=7,8,9,4,3 evicted=3" in lines[6]
    assert "table=0,1,2,7,8,9,4,3 free=6,5" in lines[6]
    assert lines[8].endswith(
        "evicted=5,4 table=- free=6,5,3,4,9,8,7,2,1,0 cached_free=9,8,7,2,1,0"
    )
    assert lines[9].startswith("totals prompt_tokens=58 hit_tokens=20")
    assert lines[10] == "page facts_matching=5/5"
    assert lines[11].endswith("load_1m_5m_15m=1.00,2.50,3.25 timed=false")


def test_simulate_rejects_a_page_fact_that_does_not_hold(capsys, monkeypatch):
    facts = list(prefix_cache_cli.PAGE_FACTS)
    facts[3] = ("time 6: the blocks of request 2", 6, "table", (0, 1, 2, 3))
    monkeypatch.setattr(prefix_cache_cli, "PAGE_FACTS", tuple(facts))

    code, lines, _ = run(capsys, "simulate")
    assert code == EXIT_REJECTED
    assert lines[10] == (
        "page facts_matching=4/5 mismatch='time 6: the blocks of request 2'"
    )


def test_simulate_rejects_a_replay_that_breaks_a_check(capsys, monkeypatch):
    def broken():
        raise PrefixCacheError("block 3: its count is not the number of its holders")

    monkeypatch.setattr(prefix_cache_cli, "replay_design_example", broken)

    code, lines, err = run(capsys, "simulate")
    assert (code, lines) == (EXIT_REJECTED, [])
    assert "rejected: the design replay broke a check" in err


def test_workload_runs_the_picked_cells_only(capsys):
    code, lines, _ = run(
        capsys,
        "workload",
        "--config",
        str(CONFIG),
        "--workload",
        "few-shot",
        "--block-size",
        "64",
        "--cache-tokens",
        "8192",
    )

    assert code == EXIT_OK and len(lines) == 3
    assert lines[0].startswith(
        "workload name=few-shot block_size=64 cache_tokens=8192 cache_blocks=128 "
        "requests=48 prompt_tokens=32467 hit_tokens=25408 hit_rate=0.782579"
    )
    assert lines[0].endswith("kv=cold-run-match")
    assert lines[1] == prefix_cache_cli.CACHE_BOUNDARY
    assert lines[2].startswith("host machine=")


@pytest.mark.parametrize(
    "extra",
    (
        ("--block-size", "32"),
        ("--cache-tokens", "1000"),
        ("--workload", "few-shot", "--output", "unused.json"),
    ),
)
def test_workload_refuses_picks_outside_the_grid_and_picks_with_output(capsys, extra):
    code, lines, err = run(capsys, "workload", "--config", str(CONFIG), *extra)

    assert (code, lines) == (EXIT_INVALID, [])
    assert "failed" in err


def test_disaggregate_prints_every_cell_and_the_model_boundary(capsys):
    code, lines, _ = run(capsys, "disaggregate", "--config", str(CONFIG))

    assert code == EXIT_OK and len(lines) == 19
    assert lines[0].startswith(
        "disaggregate device=a100-sxm4-80gb prompt=1024 output=32 streams=16 "
        "prefill_ms=47.711 decode_step_ms=7.936 colocated_step_ms=24.601"
    )
    assert "nvlink=disaggregate" in lines[0] and "infiniband=disaggregate" in lines[0]
    assert "infiniband=link-bound" in lines[6]
    assert lines[-1] == prefix_cache_cli.MODEL_BOUNDARY


def test_both_output_commands_write_the_same_verified_report(capsys, written, tmp_path):
    other = tmp_path / "workload.json"
    code, lines, _ = run(
        capsys, "workload", "--config", str(CONFIG), "--output", str(other)
    )

    assert code == EXIT_OK
    assert other.read_bytes() == written.read_bytes()
    assert lines[-1].startswith("prefix_cache_report=")
    assert "nvlink=9/0/9 infiniband=7/2/9" in lines[-1]
    report = json.loads(written.read_bytes())
    assert lines[-1].split()[0] == f"prefix_cache_report={report['report_sha256']}"


def test_verify_accepts_the_written_report_alone_and_against_its_files(capsys, written):
    code, lines, _ = run(capsys, "verify", "--report", str(written))
    assert code == EXIT_OK and lines[0].startswith("verified_prefix_cache=")

    # The config file lists its sources in another order than canonical JSON.
    code, lines, _ = run(
        capsys, "verify", "--report", str(written), "--config", str(CONFIG)
    )
    assert code == EXIT_OK
    assert "runs=18 cold_kv_matches=18/18 cells=18" in lines[0]


def test_verify_rejects_a_changed_report_and_refuses_unreadable_input(
    capsys, written, tmp_path
):
    changed = tmp_path / "changed.json"
    changed.write_bytes(written.read_bytes().replace(b'"timed":false', b'"timed":true'))
    code, _, err = run(capsys, "verify", "--report", str(changed))
    assert code == EXIT_REJECTED and "rejected" in err

    code, _, err = run(capsys, "verify", "--report", str(tmp_path / "none.json"))
    assert code == EXIT_INVALID and "failed" in err


def test_verify_rejects_a_read_report_that_its_references_cannot_rebuild(
    capsys, written, tmp_path
):
    # Every recomputed section still matches, because the model never reads
    # request_lengths. The report was read, so the refusal is exit 1, not 2.
    report = json.loads(written.read_bytes())
    del report["report_sha256"]
    plan = report["references"]["model_plan"]["content"]
    plan["request_lengths"] = "16 requests"
    pin = canonical_sha256(plan)
    report["references"]["model_plan"]["sha256"] = pin
    report["config"]["disaggregation"]["references"]["model_plan"]["sha256"] = pin
    report["config_sha256"] = canonical_sha256(report["config"])
    crafted = tmp_path / "crafted.json"
    crafted.write_bytes(canonical_json_bytes(seal_report(report)) + b"\n")

    code, lines, err = run(capsys, "verify", "--report", str(crafted))
    assert (code, lines) == (EXIT_REJECTED, [])
    assert "verify rejected: the embedded config and references do not rebuild" in err


def test_verify_against_changed_reference_files_is_refused(capsys, written, tmp_path):
    shutil.copyfile(CONFIG, tmp_path / CONFIG.name)
    for name in REFERENCED:
        shutil.copyfile(ROOT / "config" / name, tmp_path / name)
    path = tmp_path / "day-83-collective-model.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["latency"]["nvlink_step_microseconds"]["value"] = "0.7"
    path.write_text(json.dumps(raw), encoding="utf-8")

    code, _, err = run(
        capsys,
        "verify",
        "--report",
        str(written),
        "--config",
        str(tmp_path / CONFIG.name),
    )
    assert code == EXIT_INVALID and "day-83-collective-model.json changed" in err


@pytest.mark.parametrize("target", ("config", "reference", "directory"))
def test_output_never_replaces_the_config_or_a_referenced_file(
    capsys, tmp_path, target
):
    shutil.copyfile(CONFIG, tmp_path / CONFIG.name)
    for name in REFERENCED:
        shutil.copyfile(ROOT / "config" / name, tmp_path / name)
    output = {
        "config": tmp_path / CONFIG.name,
        "reference": tmp_path / REFERENCED[1],
        "directory": tmp_path,
    }[target]
    before = {path.name: path.read_bytes() for path in tmp_path.glob("*.json")}

    code, _, err = run(
        capsys,
        "disaggregate",
        "--config",
        str(tmp_path / CONFIG.name),
        "--output",
        str(output),
    )
    assert code == EXIT_INVALID and "failed" in err
    assert {path.name: path.read_bytes() for path in tmp_path.glob("*.json")} == before


def test_usage_errors_exit_2_and_abbreviations_are_refused():
    for argv in ([], ["serve"], ["disag", "--config", str(CONFIG)]):
        with pytest.raises(SystemExit) as error:
            main(argv)
        assert error.value.code == 2
