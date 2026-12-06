"""Tests of the Day 88 spec_theory_cli commands and their exit codes."""

import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import spec_theory_cli
from ai_journey.kernel_launch_io import canonical_json_bytes
from ai_journey.spec_theory_cli import EXIT_INVALID, EXIT_OK, EXIT_REJECTED, main
from ai_journey.spec_theory_config import SimulationSpec, parse_config
from ai_journey.spec_theory_report import seal_report

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/day-88-spec-theory.json"
LOADS = lambda: (1.0, 2.5, 3.25)  # noqa: E731
REFERENCED = ("day-61-inference-plan.json", "day-82-triton-tc.json")
# The seal of the report of the pinned config. The report has no host or time
# field, so each host gives the same seal. The cost rule names the context of
# the Day 61 plan and the verdict rule, the cost inputs hold the context, and
# three formula quotes hold the whole sentence of the paper.
PINNED_SHA256 = "33107336763433169a254141b2bfe883f4739538961c2eb1e6cc7e2069e49f43"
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


def run(capsys, *argv):
    code = main(list(argv), load_average=LOADS)
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "report.json"
    assert main(["cost", "--config", str(CONFIG), "--output", str(path)]) == 0
    return path


def test_tables_prints_the_formulas_the_paper_checks_and_the_draws(capsys):
    code, lines, _ = run(capsys, "tables", "--config", str(CONFIG))

    assert code == EXIT_OK
    assert lines[0] == (
        "tables config=day-88-spec-theory alphas=9 draft_costs=6 "
        "draft_tokens=1,2,3,4,5,6,7,8"
    )
    assert lines[7].startswith("tokens alpha=0.80 k1=1.800 k2=2.440")
    assert "c0.05=k13:4.674" in lines[18]
    assert lines[19] == "break_even c=0.05 k1=0.05 k2=0.10 k4=0.17 k8=0.29"
    assert lines[25] == "patterns tables=72 enumerated=4590 equation_1=72/72"
    table_4 = [line for line in lines if line.startswith("paper table=4")]
    assert len(table_4) == 12
    assert sum("point_within_rounding=false" in line for line in table_4) == 3
    assert all("range_within_rounding=true" in line for line in table_4)
    simulate = [line for line in lines if line.startswith("simulate ")]
    assert len(simulate) == 27 and all(
        line.endswith("within_z5=true") for line in simulate
    )
    assert lines[-1].endswith("load_1m_5m_15m=1.00,2.50,3.25 timed=false")


def test_tables_rejects_draws_that_miss_the_bound(capsys, monkeypatch, tmp_path):
    honest = SimulationSpec.draft
    monkeypatch.setattr(
        SimulationSpec,
        "draft",
        lambda spec, alpha: honest(spec, alpha + Fraction(1, 20)),
    )
    output = tmp_path / "report.json"

    code, lines, _ = run(
        capsys, "tables", "--config", str(CONFIG), "--output", str(output)
    )
    assert code == EXIT_REJECTED
    assert any(line.endswith("within_z5=false") for line in lines)
    assert not output.exists()


def test_each_paper_line_names_the_section_that_the_config_declares():
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["simulation"]["steps"] = 100
    raw["paper_tables"]["table_1"]["section"] = "3.6"
    raw["paper_tables"]["table_4"]["section"] = "A.2"

    lines, passed = spec_theory_cli.table_lines(parse_config(raw))
    assert passed
    paper = [line for line in lines if line.startswith("paper ")]
    assert sum(line.startswith("paper table=1 section=3.6 ") for line in paper) == 6
    assert sum(line.startswith("paper table=4 section=A.2 ") for line in paper) == 12
    assert len(paper) == 18


def test_prove_prints_each_case_and_each_draft_outcome(capsys):
    code, lines, _ = run(capsys, "prove", "--config", str(CONFIG))

    assert code == EXIT_OK
    assert lines[0].startswith(
        "prove case=uniform-draft vocabulary=4 paths=6 acceptance=3/4 sum_min=3/4"
    )
    assert lines[1] == (
        "  token=0 p=1/2 q=1/4 keep=1 kept=1/4 rejected=0 residual=1 output=1/2"
    )
    assert lines[6] == (
        "  token=0 p=1/2 q=0 keep=never-drawn kept=0 rejected=0 residual=1 output=1/2"
    )
    cases = [line for line in lines if line.startswith("prove ")]
    assert len(cases) == 8
    assert all("output_equals_target=true" in line for line in cases)


def test_prove_rejects_a_case_that_fails(capsys, monkeypatch):
    honest = spec_theory_cli.proofs_mapping

    def broken(cases):
        proofs = honest(cases)
        proofs[0]["output_equals_target"] = False
        return proofs

    monkeypatch.setattr(spec_theory_cli, "proofs_mapping", broken)
    code, lines, _ = run(capsys, "prove", "--config", str(CONFIG))
    assert code == EXIT_REJECTED
    assert "output_equals_target=false" in lines[0]


def test_cost_prints_the_rows_and_where_speculation_stops(capsys):
    code, lines, _ = run(capsys, "cost", "--config", str(CONFIG))

    assert code == EXIT_OK
    assert lines[0] == (
        "device key=a100-sxm4-80gb math_path=bf16 declared_peak_tflops=312.0 "
        "declared_gb_per_second=2039.0 ridge_flops_per_byte=153.0"
    )
    assert lines[2].startswith(
        "cost device=a100-sxm4-80gb context=256 batch=1 decode_ms=6.883 "
        "decode_bound=memory"
    )
    assert "alpha0.80=k5:2.150:speculate" in lines[2]
    stops = [line for line in lines if line.startswith("stops ")]
    assert stops[1] == (
        "stops device=a100-sxm4-80gb context=256 alpha=0.80 largest_paying_batch=128 "
        "first_batch_where_it_stops=256 first_compute_bound_decode=256 "
        "first_batch_that_does_not_fit=none"
    )
    assert lines[-2] == spec_theory_cli.BOUNDARY_LINE


def test_output_writes_a_verified_report_that_verify_accepts(written, capsys):
    report = json.loads(written.read_text(encoding="utf-8"))
    assert written.read_bytes() == canonical_json_bytes(report) + b"\n"

    code, lines, _ = run(capsys, "verify", "--report", str(written))
    assert code == EXIT_OK
    assert lines == [
        f"verified_spec_theory={report['report_sha256']} config=day-88-spec-theory "
        "gain_cells=54 table_4_point=9/12 table_4_range=12/12 simulation_cells=27 "
        f"sampling_cases=8 cost_rows=32 {spec_theory_cli.BOUNDARY_LINE}"
    ]
    code, _, _ = run(
        capsys, "verify", "--report", str(written), "--config", str(CONFIG)
    )
    assert code == EXIT_OK


def test_every_command_with_output_writes_the_same_report(written, tmp_path):
    for command in ("tables", "prove"):
        path = tmp_path / f"{command}.json"
        assert main([command, "--config", str(CONFIG), "--output", str(path)]) == 0
        assert path.read_bytes() == written.read_bytes()


def test_verify_rejects_a_tampered_report_and_fails_on_a_missing_one(
    written, tmp_path, capsys
):
    report = json.loads(written.read_text(encoding="utf-8"))
    report["cost"]["rows"][0]["decode_bound"] = "compute"
    unsealed = {k: v for k, v in report.items() if k != "report_sha256"}
    tampered = tmp_path / "tampered.json"
    tampered.write_bytes(canonical_json_bytes(seal_report(unsealed)) + b"\n")

    code, lines, err = run(capsys, "verify", "--report", str(tampered))
    assert (code, lines) == (EXIT_REJECTED, [])
    assert r"cost.rows[0].decode_bound" in err
    code, _, err = run(capsys, "verify", "--report", str(tmp_path / "missing.json"))
    assert code == EXIT_INVALID and "failed" in err


def test_output_never_replaces_the_config_or_a_referenced_file(tmp_path, capsys):
    base = tmp_path / "config"
    base.mkdir()
    shutil.copyfile(CONFIG, base / CONFIG.name)
    for name in REFERENCED:
        shutil.copyfile(ROOT / "config" / name, base / name)
    before = {path.name: path.read_bytes() for path in base.iterdir()}

    for target in (CONFIG.name, *REFERENCED):
        code, _, err = run(
            capsys,
            "cost",
            "--config",
            str(base / CONFIG.name),
            "--output",
            str(base / target),
        )
        assert code == EXIT_INVALID and "alias" in err
    assert {path.name: path.read_bytes() for path in base.iterdir()} == before


def test_invalid_inputs_exit_2(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"name": "x"}', encoding="utf-8")
    code, _, err = run(capsys, "tables", "--config", str(bad))
    assert code == EXIT_INVALID and "fields mismatch" in err

    alone = tmp_path / CONFIG.name
    shutil.copyfile(CONFIG, alone)
    code, _, err = run(capsys, "cost", "--config", str(alone))
    assert code == EXIT_INVALID and "day-61-inference-plan.json" in err
    with pytest.raises(SystemExit) as stopped:
        main(["tables"])
    assert stopped.value.code == 2
    with pytest.raises(SystemExit):
        main(["simulate", "--config", str(CONFIG)])


def without_torch(*argv):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            WITHOUT,
            ",".join(BLOCKED),
            f"{spec_theory_cli.__name__}:main",
            *argv,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_the_commands_run_without_torch_and_give_the_pinned_seal(tmp_path):
    report = tmp_path / "out" / "report.json"
    report.parent.mkdir()

    built = without_torch("prove", "--config", str(CONFIG), "--output", str(report))
    verified = without_torch("verify", "--report", str(report), "--config", str(CONFIG))

    assert built.returncode == EXIT_OK, built.stderr
    assert built.stdout.splitlines()[-1].startswith(
        f"spec_theory_report={PINNED_SHA256} config=day-88-spec-theory "
    )
    assert verified.returncode == EXIT_OK, verified.stderr
    assert verified.stdout.startswith(f"verified_spec_theory={PINNED_SHA256} ")
