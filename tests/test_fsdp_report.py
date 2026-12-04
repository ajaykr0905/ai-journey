"""Tests of the sealed Day 84 report: labels, boundary, check and seal."""

import copy
from pathlib import Path

import pytest
from test_fsdp_probe import simulated_receipts

from ai_journey.fsdp_config import FsdpLabError, load_config
from ai_journey.fsdp_probe import FsdpProbeError, TorchRunner
from ai_journey.fsdp_report import (
    BOUNDARIES,
    DIGEST_FIELD,
    MODEL_LABEL,
    SYNTHETIC_LABEL,
    TORCH_LABEL,
    build_report,
    pending_learner_work,
    report_digest,
    seal_report,
)
from ai_journey.kernel_launch_io import canonical_json_bytes

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"
CLOCK = 1_795_850_000.0


def load():
    return (1.5, 2.25, 3.0)


def simulated_runner(config, world):
    return simulated_receipts(load_config(config).sharding, world)


def test_a_model_report_has_no_check_and_the_model_boundary():
    report = build_report(CONFIG, clock=lambda: CLOCK, load_average=load)
    assert report["label"] == MODEL_LABEL
    assert report["torch_check"] is None
    boundary = report["evidence_boundary"]
    assert boundary == BOUNDARIES[MODEL_LABEL]
    assert boundary["model_states_only"] is True
    assert boundary["gpu_used"] is False and boundary["torch_fsdp_ran"] is False
    assert report["recorded_at"] == "2026-11-28T07:13:20Z"
    assert report["host_load"] == {
        "before": [1.5, 2.25, 3.0],
        "after": [1.5, 2.25, 3.0],
    }
    summary = report["summary"]
    assert summary["paper_check_within_one_unit"] is True
    assert summary["communication_matches_paper"] is True
    assert summary["decisions"] == {
        "125M": "DDP",
        "1.3B": "DDP",
        "7B": "FSDP",
        "70B": "FSDP",
    }
    assert summary["sharding_padding"]["fsdp2-per-parameter@4"] == 12
    assert summary["torch_check"] is None
    assert canonical_json_bytes(report)


def test_a_synthetic_check_reports_every_comparison():
    report = build_report(
        CONFIG, clock=lambda: CLOCK, load_average=load, runner=simulated_runner
    )
    assert report["label"] == SYNTHETIC_LABEL
    check = report["torch_check"]
    assert check["runner"] == "injected_runner"
    assert check["world_sizes"] == [2, 3, 4]
    assert check["summary"] == {
        "comparisons": 54,
        "layout_matches": 54,
        "loss_matches_local": 54,
        "grad_layout_matches": 54,
        "all_match": True,
    }
    assert report["evidence_boundary"]["torch_fsdp_ran"] is False


def test_a_mismatched_receipt_is_kept_and_counted():
    def runner(config, world):
        receipts = simulated_runner(config, world)
        if world == 3:
            receipts[1]["cases"][0]["units"][0]["values"][0] = 9.0
        return receipts

    report = build_report(CONFIG, clock=lambda: CLOCK, load_average=load, runner=runner)
    summary = report["torch_check"]["summary"]
    assert summary["layout_matches"] == 53 and summary["all_match"] is False


def test_receipts_that_are_not_cpu_gloo_are_refused():
    def runner(config, world):
        receipts = simulated_runner(config, world)
        receipts[0]["backend"] = "nccl"
        return receipts

    with pytest.raises(FsdpProbeError, match="CPU and gloo"):
        build_report(CONFIG, clock=lambda: CLOCK, load_average=load, runner=runner)


def test_a_torch_check_takes_only_the_host_clock_and_load():
    with pytest.raises(FsdpLabError, match="host clock"):
        build_report(
            CONFIG, clock=lambda: CLOCK, load_average=load, runner=TorchRunner()
        )


def test_the_seal_covers_every_other_field():
    report = build_report(CONFIG, clock=lambda: CLOCK, load_average=load)
    sealed = seal_report(report)
    assert sealed[DIGEST_FIELD] == report_digest(sealed) == report_digest(report)
    with pytest.raises(FsdpLabError, match="already sealed"):
        seal_report(sealed)
    changed = copy.deepcopy(sealed)
    changed["memory"]["rows"][0]["padded_bytes"] += 1
    assert report_digest(changed) != sealed[DIGEST_FIELD]


def test_the_pending_work_names_both_talks_and_the_two_gpu_run():
    work = pending_learner_work(load_config(CONFIG))
    assert work[0] == (
        "Ajay must still watch the talk PyTorch Distributed: Towards Large Scale "
        "Training."
    )
    assert "Fully Sharded Data Parallel" in work[1]
    assert work[2].startswith("Ajay must still train a small model with DDP on 2 GPUs")
    assert BOUNDARIES[TORCH_LABEL]["torch_fsdp_ran"] is True
    assert BOUNDARIES[TORCH_LABEL]["ddp_two_gpu_run_done"] is False
