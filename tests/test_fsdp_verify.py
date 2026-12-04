"""Tests of the independent CPU verifier of sealed Day 84 reports.

Most tamper tests seal the report again after the change, so the seal
passes and only the independent recomputation can catch the change.
"""

import copy
import json
from hashlib import sha256
from pathlib import Path

import pytest
from test_fsdp_report import CLOCK, load, simulated_runner

from ai_journey import fsdp_verify
from ai_journey.fsdp_report import DIGEST_FIELD, build_report, seal_report
from ai_journey.fsdp_verify import (
    FsdpVerificationError,
    expected_sharding,
    load_report,
    rank_record,
    verify_report,
)
from ai_journey.fsdp_config import FsdpLabError, load_config
from ai_journey.fsdp_shard import expected_rank_record

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"


@pytest.fixture(scope="module")
def model_report():
    return seal_report(build_report(CONFIG, clock=lambda: CLOCK, load_average=load))


@pytest.fixture(scope="module")
def check_report():
    return seal_report(
        build_report(
            CONFIG, clock=lambda: CLOCK, load_average=load, runner=simulated_runner
        )
    )


def reseal(report):
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    return seal_report(unsigned)


def test_sealed_reports_verify(model_report, check_report):
    assert verify_report(model_report, CONFIG) is model_report
    assert verify_report(check_report, CONFIG)["torch_check"]["summary"]["all_match"]


def test_the_array_layout_agrees_with_the_lab_simulator():
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    sharding = load_config(CONFIG).sharding
    for case, raw_case in zip(sharding.cases, raw["sharding"]["cases"]):
        for world in (1, 2, 3, 4, 5, 7):
            for rank in range(world):
                assert rank_record(raw["sharding"], raw_case, world, rank) == (
                    expected_rank_record(sharding, case, world, rank)
                )
    assert len(expected_sharding(raw)["cases"]) == 18


def mutate_memory(report):
    report["memory"]["rows"][7]["padded_bytes"] += 1


def mutate_form(report):
    report["memory"]["paper_check"]["table_1"][-2]["printed_form"] = "rounded"


def mutate_factor(report):
    report["communication"]["rows"][3]["padded_elements"] -= 1


def mutate_schedule(report):
    steps = report["communication"]["strategies"][3]["collectives"]
    steps[1]["operation"] = "reduce_scatter"


def mutate_padding(report):
    report["sharding"]["cases"][1]["padding"] = 0


def mutate_decision(report):
    report["fit"]["decisions"][2]["decision"] = "DDP"


def mutate_boundary(report):
    report["evidence_boundary"]["gpu_used"] = True


def mutate_pending(report):
    report["pending_learner_work"][0] = "Ajay watched the talk."


def mutate_summary(report):
    report["summary"]["decisions"]["70B"] = "RPC"


def mutate_config(report):
    report["config"]["model_states"]["optimizer_states"]["value"] = 8


def mutate_extra(report):
    report["notes"] = "extra"


def mutate_host_load(report):
    report["host_load"]["after"] = [1.0, 2.0]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (mutate_memory, "memory"),
        (mutate_form, "memory"),
        (mutate_factor, "communication"),
        (mutate_schedule, "communication"),
        (mutate_padding, "sharding"),
        (mutate_decision, "fit"),
        (mutate_boundary, "evidence_boundary"),
        (mutate_pending, "pending"),
        (mutate_summary, "summary"),
        (mutate_config, "config"),
        (mutate_extra, "fields"),
        (mutate_host_load, "load average"),
    ],
)
def test_a_resealed_tamper_fails_recomputation(model_report, mutate, message):
    changed = copy.deepcopy(model_report)
    mutate(changed)
    with pytest.raises(FsdpVerificationError, match=message):
        verify_report(reseal(changed), CONFIG)


def test_a_tamper_without_a_new_seal_fails_the_seal(model_report):
    changed = copy.deepcopy(model_report)
    changed["memory"]["rows"][0]["padded_bytes"] += 1
    with pytest.raises(FsdpVerificationError, match="seal"):
        verify_report(changed, CONFIG)


def test_a_changed_receipt_must_change_its_comparison(check_report):
    changed = copy.deepcopy(check_report)
    receipt = changed["torch_check"]["runs"][1]["receipts"][2]
    receipt["cases"][0]["units"][0]["values"][-1] = 7.0
    with pytest.raises(FsdpVerificationError, match="comparisons"):
        verify_report(reseal(changed), CONFIG)

    index = next(
        position
        for position, row in enumerate(changed["torch_check"]["comparisons"])
        if (row["world_size"], row["rank"], row["case"]) == (3, 2, "fsdp1-full-shard")
    )
    row = changed["torch_check"]["comparisons"][index]
    row.update(layout_matches=False, mismatched_fields=["values"])
    summary = changed["torch_check"]["summary"]
    summary.update(layout_matches=53, all_match=False)
    changed["summary"]["torch_check"] = summary
    verified = verify_report(reseal(changed), CONFIG)
    assert verified["torch_check"]["summary"]["all_match"] is False


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("torch_check", "runner"), "torch_runner", "runner"),
        (("torch_check", "backend"), "nccl", "CPU and gloo"),
        (("torch_check", "world_sizes"), [2, 3], "world size"),
        (("label",), "declared_model", "evidence_boundary"),
    ],
)
def test_the_check_section_must_fit_its_label(check_report, path, value, message):
    changed = copy.deepcopy(check_report)
    target = changed
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(FsdpVerificationError, match=message):
        verify_report(reseal(changed), CONFIG)


def test_a_receipt_from_another_backend_is_refused(check_report):
    changed = copy.deepcopy(check_report)
    changed["torch_check"]["runs"][0]["receipts"][1]["backend"] = "nccl"
    with pytest.raises(FsdpVerificationError, match="CPU and gloo"):
        verify_report(reseal(changed), CONFIG)
    changed = copy.deepcopy(check_report)
    changed["torch_check"]["runs"][0]["receipts"][1]["torch_version"] = "2.0.0"
    with pytest.raises(FsdpVerificationError, match="torch versions"):
        verify_report(reseal(changed), CONFIG)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("schema_version",), True, "schema"),
        (("schema_version",), 1.0, "schema"),
        (("torch_check", "world_sizes"), [2.0, 3, 4], "world size"),
        (("torch_check", "runs", 0, "world_size"), 2.0, "out of order"),
        (
            ("torch_check", "runs", 1, "receipts", 0, "world_size"),
            3.0,
            "another world size",
        ),
    ],
)
def test_a_resealed_number_of_another_json_type_is_rejected(
    check_report, path, value, message
):
    """``==`` says that True equals 1 and that 2.0 equals 2; the verifier must not."""

    changed = copy.deepcopy(check_report)
    target = changed
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(FsdpVerificationError, match=message):
        verify_report(reseal(changed), CONFIG)


@pytest.mark.parametrize(
    ("field", "position", "value"),
    [
        ("values", -1, -0.0),
        ("values", -1, 0),
        ("infos", 4, [1, 0, 9, 12, 20]),
    ],
)
def test_a_receipt_layout_must_match_in_json_type_and_bits(
    check_report, field, position, value
):
    """A torch value that == calls equal, but not bit for bit, is no match."""

    changed = copy.deepcopy(check_report)
    unit = changed["torch_check"]["runs"][1]["receipts"][2]["cases"][0]["units"][0]
    assert type(unit["values"][-1]) is float and unit["values"][-1] == 0.0
    assert unit["infos"][4] == [True, 0, 9, 12, 20]
    unit[field][position] = value
    with pytest.raises(FsdpVerificationError, match="comparisons"):
        verify_report(reseal(changed), CONFIG)


def test_the_shard_label_needs_the_torch_constants(model_report, tmp_path, monkeypatch):
    """A forged config that skips the loader cannot keep the torch 2.15 label."""

    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["sharding"]["alignment_bytes"]["value"] = 32
    other = tmp_path / "other.json"
    other.write_text(json.dumps(document))
    changed = copy.deepcopy(model_report)
    changed["config"] = document
    changed["config_sha256"] = sha256(other.read_bytes()).hexdigest()
    with monkeypatch.context() as patch:
        patch.setattr(fsdp_verify, "_TORCH_SHARDING", ())
        changed["sharding"] = expected_sharding(document)
        changed["summary"] = fsdp_verify._expected_summary(changed)
        forged = reseal(changed)
        assert verify_report(forged, other) is forged
    with pytest.raises(FsdpVerificationError, match="torch 2.15.0"):
        verify_report(forged, other)


def test_a_model_report_must_not_hold_a_check(model_report, check_report):
    changed = copy.deepcopy(model_report)
    changed["torch_check"] = copy.deepcopy(check_report["torch_check"])
    changed["summary"]["torch_check"] = changed["torch_check"]["summary"]
    with pytest.raises(FsdpVerificationError, match="no check section"):
        verify_report(reseal(changed), CONFIG)


def test_another_config_is_refused(model_report, tmp_path):
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["fit"]["device_memory"]["value"] = 16_000_000_000
    other = tmp_path / "other.json"
    other.write_text(json.dumps(document))
    with pytest.raises(FsdpVerificationError, match="another config"):
        verify_report(model_report, other)


def test_report_files_are_read_strictly(model_report, tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(model_report))
    assert load_report(good, CONFIG)[DIGEST_FIELD] == model_report[DIGEST_FIELD]
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(
        json.dumps(model_report).replace('"kind":', '"kind": "x", "kind":', 1)
    )
    with pytest.raises(FsdpLabError, match="duplicate"):
        load_report(duplicate, CONFIG)
    nan = tmp_path / "nan.json"
    text = json.dumps(model_report)
    assert '"before": [1.5,' in text
    nan.write_text(text.replace('"before": [1.5,', '"before": [NaN,', 1))
    with pytest.raises(FsdpLabError, match="non-finite"):
        load_report(nan, CONFIG)
    with pytest.raises(FsdpLabError, match="regular"):
        load_report(tmp_path / "absent.json", CONFIG)
    with pytest.raises(FsdpLabError, match="config"):
        verify_report(model_report, tmp_path / "absent-config.json")
    with pytest.raises(TypeError):
        load_report(str(good), CONFIG)


@pytest.mark.parametrize(
    ("path", "message"),
    [
        (("host_load", "before", 0), "load average"),
        (("torch_check", "runs", 0, "receipts", 0, "cases", 0, "loss"), "finite"),
        (("torch_check", "runs", 1, "receipts", 2, "cases", 5, "local_loss"), "finite"),
    ],
)
def test_a_number_that_no_float_holds_is_rejected_not_a_crash(
    check_report, path, message
):
    """JSON integers have no size limit, so 10**400 must fail as a rejection."""

    changed = copy.deepcopy(check_report)
    target = changed
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = 10**400
    with pytest.raises(FsdpVerificationError, match=message):
        verify_report(reseal(changed), CONFIG)


def test_the_verifier_applies_its_own_loss_tolerance(check_report):
    near = copy.deepcopy(check_report)
    near["torch_check"]["runs"][0]["receipts"][0]["cases"][0]["loss"] = 1.5 + 1e-9
    assert verify_report(reseal(near), CONFIG)["torch_check"]["summary"]["all_match"]
    far = copy.deepcopy(check_report)
    far["torch_check"]["runs"][0]["receipts"][0]["cases"][0]["loss"] = 1.6
    with pytest.raises(FsdpVerificationError, match="comparisons"):
        verify_report(reseal(far), CONFIG)


def test_a_receipt_grad_layout_must_match_in_json_type(check_report):
    changed = copy.deepcopy(check_report)
    observed = changed["torch_check"]["runs"][0]["receipts"][0]["cases"][0]
    assert observed["grad_layout"] == [26]
    observed["grad_layout"] = [26.0]
    with pytest.raises(FsdpVerificationError, match="comparisons"):
        verify_report(reseal(changed), CONFIG)
