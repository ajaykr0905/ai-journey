"""Tests of the simulate, model and verify commands and their exit codes."""

import json
from pathlib import Path

import pytest

from ai_journey import collective_cli, collective_report
from ai_journey.collective_cli import EXIT_INVALID, EXIT_OK, EXIT_REJECTED, main
from ai_journey.collective_schedule import AllReduceCheck

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/day-83-collective-model.json"


def quiet_load():
    return (1.5, 1.25, 1.0)


def run(capsys, *argv):
    code = main(list(argv), load_average=quiet_load)
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


def test_simulate_prints_each_step_and_checks_numpy_sum(capsys):
    code, lines, _ = run(
        capsys, "simulate", "--algorithm", "ring", "--ranks", "4", "--elements", "10"
    )

    assert code == EXIT_OK
    assert lines[0] == (
        "simulate algorithm=ring ranks=4 elements=10 element_bytes=4 seed=83 "
        "chunks=0:3,3:6,6:8,8:10"
    )
    steps = [line for line in lines if line.startswith("step=")]
    assert len(steps) == 6
    assert steps[0] == (
        "step=1 phase=reduce_scatter critical_bytes=12 transfers="
        "0->1:chunk0[0:3]:12B:reduce,1->2:chunk1[3:6]:12B:reduce,"
        "2->3:chunk2[6:8]:8B:reduce,3->0:chunk3[8:10]:8B:reduce"
    )
    assert "formula=match" in lines[-3] and "critical_bytes=72" in lines[-3]
    assert lines[-2].startswith("check ranks_matching_sum=4/4 contributions_exact=true")
    assert lines[-2].endswith("numpy_sum=match")
    assert lines[-1].endswith("load_1m_5m_15m=1.50,1.25,1.00 timed=false")


def test_simulate_names_the_tree_nodes_of_a_double_tree(capsys):
    code, lines, _ = run(
        capsys,
        "simulate",
        "--algorithm",
        "double_tree",
        "--ranks",
        "5",
        "--elements",
        "9",
    )

    assert code == EXIT_OK
    assert lines[1] == (
        "trees first_nodes=[0, 2, 4] second_nodes=[0, 1, 3] nodes_in_both=[0]"
    )
    assert sum(line.startswith("step=") for line in lines) == 6


@pytest.mark.parametrize(
    "argv",
    (
        ("--algorithm", "ring", "--ranks", "1", "--elements", "8"),
        ("--algorithm", "tree", "--ranks", "4", "--elements", "0"),
        ("--algorithm", "ring", "--ranks", "64", "--elements", "2000"),
        ("--algorithm", "tree", "--ranks", "2", "--elements", "1000000000"),
        ("--algorithm", "ring", "--ranks", "4", "--elements", "8", "--seed", "-1"),
    ),
)
def test_simulate_refuses_a_bad_shape_with_code_2(capsys, argv):
    code, lines, error = run(capsys, "simulate", *argv)

    assert code == EXIT_INVALID and lines == []
    assert error.startswith("collective simulate failed:")


def test_model_prints_every_placement_and_size_then_the_boundary(capsys):
    code, lines, _ = run(capsys, "model", "--config", str(CONFIG))

    assert code == EXIT_OK
    assert len(lines) == 10 * (1 + 21) + 1
    assert lines[0] == (
        "model system=a100-nvswitch-hdr nodes=1 ranks=8 link=nvlink "
        "alpha_us=0.600 beta_gb_per_second=300.000 "
        "crossover_tree_bytes=174545.5 crossover_double_tree_bytes=443076.9"
    )
    assert lines[1].endswith("fastest=double_tree")
    assert lines[21].startswith(
        "model system=a100-nvswitch-hdr nodes=1 bytes=1073741824"
    )
    assert lines[21].endswith("fastest=ring")
    assert lines[-1] == collective_cli.BOUNDARY_LINE


def test_model_writes_a_report_that_verify_accepts(capsys, tmp_path):
    report = tmp_path / "out" / "report.json"
    code, lines, _ = run(
        capsys, "model", "--config", str(CONFIG), "--output", str(report)
    )

    assert code == EXIT_OK
    assert lines[-1].startswith("collective_report=")
    assert "numpy_sum=315/315 formulas=315/315" in lines[-1]
    code, lines, _ = run(
        capsys, "verify", "--report", str(report), "--config", str(CONFIG)
    )
    assert code == EXIT_OK
    assert lines[0].startswith("verified_collective=")
    assert "nccl=false" in lines[0] and "timed=false" in lines[0]

    tampered = json.loads(report.read_bytes())
    tampered["summary"]["placements"] = 9
    report.write_text(
        json.dumps(tampered, sort_keys=True, separators=(",", ":")) + "\n"
    )
    code, _, error = run(capsys, "verify", "--report", str(report))
    assert code == EXIT_REJECTED
    assert "rejected" in error


def test_model_refuses_to_write_over_its_config(capsys, tmp_path):
    copy = tmp_path / "config.json"
    copy.write_bytes(CONFIG.read_bytes())
    code, _, error = run(capsys, "model", "--config", str(copy), "--output", str(copy))

    assert code == EXIT_INVALID and "alias" in error
    assert copy.read_bytes() == CONFIG.read_bytes()


def test_model_exits_1_when_a_run_of_the_build_misses_numpy_sum(
    capsys, tmp_path, monkeypatch
):
    def failing(schedule, seed):
        return AllReduceCheck(
            schedule.algorithm,
            schedule.ranks,
            schedule.elements,
            seed,
            "0" * 64,
            "0" * 64,
            schedule.ranks - 1,
            True,
        )

    monkeypatch.setattr(collective_report, "check_allreduce", failing)
    report = tmp_path / "report.json"
    code, lines, error = run(
        capsys, "model", "--config", str(CONFIG), "--output", str(report)
    )

    # A simulated run failed its check, so the code is 1, not the input code 2.
    assert code == EXIT_REJECTED and lines == []
    assert error.startswith("collective model rejected:")
    assert "did not match numpy.sum" in error
    assert not report.exists()


def test_verify_refuses_a_report_from_another_config(capsys, tmp_path):
    report = tmp_path / "report.json"
    assert (
        run(capsys, "model", "--config", str(CONFIG), "--output", str(report))[0] == 0
    )
    other = json.loads(CONFIG.read_bytes())
    other["name"] = "another-model"
    path = tmp_path / "other.json"
    path.write_text(json.dumps(other))

    code, _, error = run(
        capsys, "verify", "--report", str(report), "--config", str(path)
    )
    assert code == EXIT_REJECTED and "not built from this config" in error
    code, _, error = run(capsys, "verify", "--report", str(tmp_path / "missing.json"))
    assert code == EXIT_INVALID and "failed" in error


def test_the_parser_refuses_abbreviations_and_unknown_algorithms():
    with pytest.raises(SystemExit) as error:
        collective_cli.build_parser().parse_args(
            ["simulate", "--algo", "ring", "--ranks", "4", "--elements", "8"]
        )
    assert error.value.code == 2
    with pytest.raises(SystemExit):
        collective_cli.build_parser().parse_args(
            ["simulate", "--algorithm", "butterfly", "--ranks", "4", "--elements", "8"]
        )
    assert collective_cli.EXIT_UNAVAILABLE == 3
    assert collective_cli.PROG == "ai-journey-collective"
