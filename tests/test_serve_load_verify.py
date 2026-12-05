"""Tamper tests of the Day 87 verifier on SYNTHETIC reports.

Each case changes one field of a sealed synthetic report, seals it again
and expects the verifier to name the broken section. A changed field that
is not sealed again fails on the digest first.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from ai_journey.serve_load_cli import EXIT_REJECTED, main
from ai_journey.serve_load_config import parse_config
from ai_journey.serve_load_report import measure_report
from ai_journey.serve_load_verify import ServeLoadVerificationError, verify_report
from test_serve_load_config import small_config, small_mapping
from test_serve_load_report import synthetic_report, two_device_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sealed():
    return synthetic_report(two_device_config(), devices=("cpu", "mps"))


def reseal(report):
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    return seal_report(unsigned)


def edited(report, change):
    copied = copy.deepcopy(report)
    change(copied)
    return reseal(copied)


def side(report, index=1):
    return report["sides"][index]


def test_a_synthetic_report_verifies_and_returns_its_summary(sealed):
    summary = verify_report(sealed, config=two_device_config())

    assert summary["report_sha256"] == sealed[DIGEST_FIELD]
    assert summary["measured"] is False
    assert summary["scope"] == "synthetic_runner"
    assert summary["devices"] == ["cpu", "mps"]
    assert summary["timed_passes"] == 18
    assert [row["side"] for row in summary["rows"]][:2] == [
        "cpu-batch-1",
        "cpu-batch-2",
    ]


def test_a_report_without_one_device_verifies_with_its_reason():
    report = synthetic_report(
        two_device_config(), devices=("cpu",), skipped=(("mps", "mps_unavailable"),)
    )

    assert verify_report(report)["skipped"] == {"mps": "mps_unavailable"}


def test_an_edit_that_is_not_sealed_again_fails_on_the_digest(sealed):
    copied = copy.deepcopy(sealed)
    copied["summary"]["timed_passes"] += 1

    with pytest.raises(ServeLoadVerificationError, match="digest"):
        verify_report(copied)


def test_the_report_names_the_fields_that_the_cpu_cannot_recompute(sealed):
    cannot = " ".join(sealed["verification"]["cannot_recompute"])

    for field in ("tick_ns", "reference outputs", "model digest", "load averages"):
        assert field in cannot


def set_path(path, value):
    def change(report):
        target = report
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


def bump_tick(report):
    side(report)["passes"][1]["tick_ns"][3] += 10**6


def drop_tick(report):
    side(report)["passes"][0]["tick_ns"].pop()


def zero_tick(report):
    side(report)["passes"][0]["tick_ns"][0] = 0


def move_position(report):
    item = side(report)["passes"][2]
    item["position"] = (item["position"] + 1) % 6


def swap_repeats(report):
    passes = side(report)["passes"]
    passes[0]["repeat"], passes[1]["repeat"] = 1, 0


def float_batch(report):
    side(report)["batch_size"] = 2.0


def faster_ttft(report):
    side(report)["ttft"]["median_ns"] -= 1


def cheaper_row(report):
    report["costs"]["rows"][0]["usd_per_million_output_tokens"] *= 0.5


def other_price(report):
    report["config"]["prices"][0]["usd_per_hour"]["value"] = "1.5"


def claim_vllm(report):
    report["evidence_boundary"]["vllm_used"] = True


def claim_measurement(report):
    report["measured"] = True


def other_token(report):
    report["reference"]["outputs"][0][0] = (
        report["reference"]["outputs"][0][0] + 1
    ) % 32


def outside_token(report):
    report["reference"]["outputs"][0][0] = 32


def unknown_reason(report):
    report["devices"]["run"] = ["cpu"]
    report["devices"]["skipped"] = {"mps": "it was busy"}


def short_run(report):
    report["run"]["elapsed_ns"] = 10


def long_run(report):
    report["run"]["elapsed_ns"] = report["run"]["max_runtime_ns"] + 1


def wider_model(report):
    report["models"]["rows"][2]["kv_allocated_bytes"] += 1


def fewer_tokens(report):
    side(report)["output_tokens"] -= 1


def extra_field(report):
    report["notes"] = "trust me"


def summary_row(report):
    report["summary"]["rows"][0]["output_tokens_per_second"] += 1.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (bump_tick, "side cpu-batch-2 does not match"),
        (drop_tick, "one positive duration for each tick"),
        (zero_tick, "one positive duration for each tick"),
        (move_position, "breaks the rotation"),
        (swap_repeats, "breaks the rotation"),
        (float_batch, "side cpu-batch-2 does not match"),
        (faster_ttft, "side cpu-batch-2 does not match"),
        (fewer_tokens, "side cpu-batch-2 does not match"),
        (cheaper_row, "costs does not match"),
        (other_price, "config digest"),
        (set_path(["config_sha256"], "0" * 64), "config digest"),
        (claim_vllm, "evidence_boundary does not match"),
        (claim_measurement, "host timer"),
        (
            set_path(
                ["label"], "host-specific in-process serving load-test measurement"
            ),
            "label",
        ),
        (set_path(["mix", "mix_sha256"], "1" * 64), "mix does not match"),
        (set_path(["model", "parameter_count"], 1), "model does not match"),
        (set_path(["model", "model_sha256"], "xyz"), "model fields"),
        (other_token, "do not match their digest"),
        (outside_token, "in-vocabulary output"),
        (set_path(["reference", "min_lead"], "0.1"), "min_lead"),
        (set_path(["reference", "min_lead"], 0.0), "min_lead"),
        (set_path(["reference", "min_lead"], -0.25), "min_lead"),
        (unknown_reason, "known reason"),
        (set_path(["devices", "run"], ["mps", "cpu"]), "start with cpu"),
        (set_path(["devices", "cpu_threads"], 2), "CPU threads"),
        (set_path(["host_load", "before"], [1, 1.0, 1.0]), "nonnegative floats"),
        (set_path(["checks", "mismatched_passes"], 1), "checks does not match"),
        (short_run, "within its budget"),
        (long_run, "within its budget"),
        (wider_model, "models does not match"),
        (set_path(["verification", "recomputed"], []), "verification"),
        (summary_row, "summary does not match"),
        (extra_field, "report fields"),
        (set_path(["environment", "cpu_count"], 0), "cpu_count"),
        (set_path(["method", "engine"], "a faster engine"), "method"),
        (set_path(["percentile_method"], "linear interpolation"), "percentile"),
        (set_path(["kind"], "gloo_allreduce_cpu"), "schema or kind"),
        (set_path(["schema_version"], 1.0), "schema or kind"),
    ],
)
def test_a_resealed_tamper_names_the_broken_section(sealed, change, message):
    with pytest.raises(ServeLoadVerificationError, match=message):
        verify_report(edited(sealed, change))


@pytest.mark.parametrize("reason", [[], {}, "torch_not_importable"])
def test_a_skip_reason_that_no_run_can_give_is_rejected(reason, tmp_path):
    # The CPU side imports torch before MPS is checked, so a skipped MPS side
    # has one of the two MPS reasons of device_status, always a string.
    report = synthetic_report(
        two_device_config(), devices=("cpu",), skipped=(("mps", "mps_unavailable"),)
    )

    def change(copied):
        copied["devices"]["skipped"]["mps"] = reason
        copied["summary"]["skipped"]["mps"] = reason

    tampered = edited(report, change)
    path = tmp_path / "report.json"
    path.write_bytes(canonical_json_bytes(tampered) + b"\n")

    with pytest.raises(ServeLoadVerificationError, match="known reason"):
        verify_report(tampered)
    assert main(["verify", "--report", str(path)]) == EXIT_REJECTED


def test_the_verifier_binds_a_report_to_its_config(sealed):
    other = parse_config(small_mapping(devices=["cpu", "mps"], repeats=4))

    with pytest.raises(ServeLoadVerificationError, match="another config"):
        verify_report(sealed, config=other)
    with pytest.raises(ServeLoadVerificationError, match="another config"):
        verify_report(sealed, config=small_config())


def test_the_verifier_runs_where_torch_cannot_be_imported(sealed, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(sealed), encoding="utf-8")
    code = (
        "import json, sys; sys.modules['torch'] = None; "
        "from ai_journey.serve_load_verify import verify_report; "
        f"summary = verify_report(json.load(open({str(path)!r}))); "
        "print(summary['report_sha256'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == sealed[DIGEST_FIELD]


def test_a_real_cpu_report_verifies_as_a_measurement():
    report = measure_report(small_config(), load_average=lambda: (1.0, 1.0, 1.0))

    summary = verify_report(report, config=small_config())

    assert summary["measured"] is True
    assert summary["scope"] == "local_engine_this_host"
    assert summary["mismatched_passes"] == 0
