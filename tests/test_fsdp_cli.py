"""Tests of the fsdp_cli model, shard and verify commands and their exit codes."""

import json
from pathlib import Path

import pytest
from test_fsdp_report import CLOCK, load, simulated_runner

from ai_journey import fsdp_cli
from ai_journey.fsdp_probe import torch_unavailable_reason
from ai_journey.fsdp_report import DIGEST_FIELD, seal_report
from ai_journey.fsdp_verify import FsdpVerificationError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"
UNAVAILABLE = torch_unavailable_reason()


def run(argv, **keywords):
    keywords.setdefault("clock", lambda: CLOCK)
    keywords.setdefault("load_average", load)
    return fsdp_cli.main([str(item) for item in argv], **keywords)


def test_model_prints_every_table_and_writes_a_report_that_verifies(tmp_path, capsys):
    output = tmp_path / "model.json"
    assert run(["model", "--config", CONFIG, "--output", output]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert (
        "fsdp_memory size=7B world=8 ddp_gb=112.000 zero1_gb=38.500 "
        "zero2_gb=26.250 zero3_gb=14.000 zero3_padding=0"
    ) in lines
    assert (
        "fsdp_paper_check values=58 within_one_unit=58 exact=34 rounded=16 "
        "truncated=8 other=0"
    ) in lines
    assert (
        "fsdp_comm size=70B world=1024 ddp_gb=279.727 zero1_gb=279.727 "
        "zero2_gb=279.727 zero3_gb=419.590 zero3_over_ddp=1.500000"
    ) in lines
    assert (
        "fsdp_shard case=fsdp1-per-layer world=4 padding=4 "
        "held_per_rank=5,5,5,5/2,2,2,2/7,7,7,7"
    ) in lines
    assert (
        "fsdp_fit size=70B decision=FSDP replica_gb=1120.000 device_gb=32.000 "
        "smallest_world=zero-1:none,zero-2:none,zero-3:64"
    ) in lines
    assert lines[-1].startswith("fsdp_model=")
    assert lines[-1].endswith(
        "label=declared_model load_before=1.50,2.25,3.00 load_after=1.50,2.25,3.00 "
        "gpu=false nccl=false memory_measured=false time_measured=false"
    )
    assert len(lines) == 1 + 32 + 1 + 32 + 18 + 4 + 1
    assert run(["verify", "--report", output, "--config", CONFIG]) == 0
    assert capsys.readouterr().out.startswith("verified_fsdp_model=")


def test_shard_with_an_injected_runner_is_synthetic(tmp_path, capsys):
    output = tmp_path / "check.json"
    assert (
        run(["shard", "--config", CONFIG, "--output", output], runner=simulated_runner)
        == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == [
        "fsdp_check world=2 comparisons=12 layout_matches=12 loss_matches=12 "
        "grad_layout_matches=12",
        "fsdp_check world=3 comparisons=18 layout_matches=18 loss_matches=18 "
        "grad_layout_matches=18",
        "fsdp_check world=4 comparisons=24 layout_matches=24 loss_matches=24 "
        "grad_layout_matches=24",
    ]
    assert lines[3] == (
        "fsdp_check_summary runner=injected_runner torch=2.15.0 backend=gloo "
        "all_match=true"
    )
    assert "label=synthetic_check" in lines[4]
    report = json.loads(output.read_text())
    assert report["label"] == "synthetic_check"
    assert run(["verify", "--report", output, "--config", CONFIG]) == 0


def test_a_mismatch_still_writes_the_report_and_exits_1(tmp_path, capsys):
    def runner(config, world):
        receipts = simulated_runner(config, world)
        receipts[0]["cases"][1]["units"][0]["infos"][0][1] = 5
        return receipts

    output = tmp_path / "check.json"
    assert run(["shard", "--config", CONFIG, "--output", output], runner=runner) == 1
    captured = capsys.readouterr()
    assert "rejected: 51 of 54 rank records match" in captured.err
    assert output.is_file()
    assert run(["verify", "--report", output, "--config", CONFIG]) == 1


def test_a_report_that_its_own_verifier_rejects_is_not_written(
    tmp_path, monkeypatch, capsys
):
    def reject(report, config):
        raise FsdpVerificationError("forced rejection")

    monkeypatch.setattr(fsdp_cli, "verify_report", reject)
    output = tmp_path / "model.json"
    assert run(["model", "--config", CONFIG, "--output", output]) == 1
    assert "rejected: forced rejection" in capsys.readouterr().err
    assert not output.exists()


def test_shard_stops_with_3_before_it_writes_anything(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fsdp_cli, "torch_unavailable_reason", lambda: "no gloo here")
    output = tmp_path / "absent" / "check.json"
    assert run(["shard", "--config", CONFIG, "--output", output]) == 3
    assert "unavailable: no gloo here" in capsys.readouterr().err
    assert not output.parent.exists()


def test_verify_rejects_a_tampered_report_with_1(tmp_path, capsys):
    output = tmp_path / "model.json"
    assert run(["model", "--config", CONFIG, "--output", output]) == 0
    report = json.loads(output.read_text())
    report["fit"]["decisions"][0]["decision"] = "FSDP"
    output.write_text(json.dumps(report))
    capsys.readouterr()
    assert run(["verify", "--report", output, "--config", CONFIG]) == 1
    assert "rejected: report seal does not match" in capsys.readouterr().err


def test_verify_rejects_a_resealed_huge_load_with_1_not_a_traceback(tmp_path, capsys):
    output = tmp_path / "model.json"
    assert run(["model", "--config", CONFIG, "--output", output]) == 0
    report = json.loads(output.read_text())
    report["host_load"]["before"][0] = 10**400
    del report[DIGEST_FIELD]
    output.write_text(json.dumps(seal_report(report)))
    capsys.readouterr()
    assert run(["verify", "--report", output, "--config", CONFIG]) == 1
    assert "rejected: a load average" in capsys.readouterr().err


def test_invalid_inputs_and_outputs_exit_2(tmp_path, capsys):
    assert run(["model", "--config", CONFIG, "--output", CONFIG]) == 2
    assert run(["model", "--config", CONFIG, "--output", tmp_path]) == 2
    assert run(["model", "--config", tmp_path / "absent.json"]) == 2
    broken = tmp_path / "broken.json"
    broken.write_text("{")
    assert run(["verify", "--report", broken, "--config", CONFIG]) == 2
    assert "failed" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        run(["model"])
    assert error.value.code == 2
    with pytest.raises(SystemExit):
        run(["model", "--conf", CONFIG])


def test_a_report_too_large_for_verify_is_not_written(tmp_path, monkeypatch, capsys):
    """A config that the loader accepts can give a report over the read limit."""

    from ai_journey.fsdp_verify import MAX_REPORT_BYTES

    assert fsdp_cli.MAX_REPORT_BYTES == MAX_REPORT_BYTES
    monkeypatch.setattr(fsdp_cli, "MAX_REPORT_BYTES", 4096)
    output = tmp_path / "model.json"
    assert run(["model", "--config", CONFIG, "--output", output]) == 2
    assert "failed: report exceeds 4096 bytes" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.skipif(UNAVAILABLE is not None, reason=f"FSDP on CPU: {UNAVAILABLE}")
def test_shard_runs_torch_fsdp_on_cpu_gloo(tmp_path, capsys):
    output = tmp_path / "torch.json"
    assert (
        fsdp_cli.main(["shard", "--config", str(CONFIG), "--output", str(output)]) == 0
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[3].startswith("fsdp_check_summary runner=torch_runner")
    assert lines[3].endswith("all_match=true")
    assert "label=torch_cpu_gloo_check" in lines[4]
    report = json.loads(output.read_text())
    assert report["evidence_boundary"]["torch_fsdp_ran"] is True
    assert report["evidence_boundary"]["gpu_used"] is False
    assert (
        fsdp_cli.main(["verify", "--report", str(output), "--config", str(CONFIG)]) == 0
    )
