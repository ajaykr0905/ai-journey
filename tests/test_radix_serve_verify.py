"""The CPU verifier rebuilds every derived field and refuses each tampered one.

Each tamper test edits one field and seals the report again, so the digest
matches and only the rebuild can catch the edit. The verifier compares JSON
types strictly, so 1, 1.0 and true differ.
"""

import copy
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from ai_journey.radix_serve_config import RadixServeError
from ai_journey.radix_serve_io import load_report, save_report
from ai_journey.radix_serve_report import CANNOT_RECOMPUTE, measure_report
from ai_journey.radix_serve_verify import RadixServeVerificationError, verify_report
from test_radix_serve_config import small_config
from test_radix_serve_report import synthetic_runner

MPS = ("cpu", "mps")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report():
    config = small_config(devices=list(MPS))
    return measure_report(config, devices=MPS, runner=synthetic_runner(MPS))


def resealed(report, edit):
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    edited = copy.deepcopy(unsigned)
    edit(edited)
    return seal_report(edited)


def side_of(report, name):
    return next(side for side in report["sides"] if side["side"] == name)


def test_a_synthetic_report_verifies_against_its_config(report):
    config = small_config(devices=list(MPS))
    summary = verify_report(report, config=config)

    assert summary["report_sha256"] == report[DIGEST_FIELD]
    assert summary["measured"] is False
    assert summary["scope"] == "synthetic_runner"
    assert summary["devices"] == list(MPS)
    assert summary["mismatched_sequences"] == 0
    assert len(summary["rows"]) == 48


def test_the_report_must_come_from_the_given_config(report):
    with pytest.raises(RadixServeVerificationError, match="another config"):
        verify_report(report, config=small_config())


def test_an_edit_without_a_new_seal_fails_on_the_digest(report):
    edited = copy.deepcopy(report)
    edited["sides"][0]["passes"][0]["tick_ns"][0] += 1

    with pytest.raises(RadixServeVerificationError, match="digest"):
        verify_report(edited)


def first_tick(report):
    report["sides"][5]["passes"][1]["tick_ns"][0] += 1


def hit_tokens(report):
    side_of(report, "cpu-few-shot-reuse-lpm-batch-1")["plan"]["hit_tokens"] += 1


def tree_bytes(report):
    side_of(report, "mps-shared-system-prompt-reuse-fcfs-batch-2")["kv"][
        "tree_peak_bytes"
    ] -= 512


def slope(report):
    report["fits"][1]["slope_ns_per_token"] += 1.0


def residual(report):
    report["explanations"][3]["residual_ns"] = 7.0


def chat_answer(report):
    record = report["workloads"][1]
    record["outputs"][0][0] = (record["outputs"][0][0] + 1) % 64
    digest = sha256(canonical_json_bytes(record["outputs"])).hexdigest()
    record["outputs_sha256"] = digest


def float_batch(report):
    report["sides"][0]["batch_size"] = 1.0


def bool_count(report):
    report["checks"]["mismatched_sequences"] = False


def zero_lead(report):
    report["workloads"][2]["min_lead"] = 0.0


def integer_load(report):
    report["sides"][0]["passes"][0]["load_before"] = [1, 1.25, 1.0]


def short_run(report):
    report["run"]["elapsed_ns"] = 1000


def extra_field(report):
    report["note"] = "faster"


def measured_flag(report):
    report["measured"] = True


def allocator(report):
    side_of(report, "mps-control-reuse-lpm-batch-2")["kv"]["device_allocated_bytes"][
        "start"
    ] = 10**12


def cpu_allocator(report):
    report["sides"][0]["kv"]["device_allocated_bytes"] = {
        "start": 1,
        "peak": 1,
        "end": 1,
    }


def skipped(report):
    report["devices"]["run"] = ["cpu"]
    report["devices"]["skipped"] = {"mps": "maybe"}


def reordered(report):
    report["sides"][0], report["sides"][1] = report["sides"][1], report["sides"][0]


def summary_row(report):
    report["summary"]["rows"][4]["ttft_median_ns"] += 1


def method_text(report):
    report["method"]["order"] = "any order"


def environment_path(report):
    report["environment"]["platform_system"] = "/Users/someone"


def prompt_count(report):
    report["workloads"][0]["prompt_tokens"] += 1


def rotation(report):
    report["sides"][2]["passes"][0]["position"] += 1


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (first_tick, "side cpu-shared-system-prompt-reuse-lpm-batch-2"),
        (hit_tokens, "side cpu-few-shot-reuse-lpm-batch-1"),
        (tree_bytes, "side mps-shared-system-prompt-reuse-fcfs-batch-2"),
        (slope, "fits"),
        (residual, "explanations"),
        (chat_answer, "workload multi-turn-chat"),
        (float_batch, "side cpu-shared-system-prompt-no-reuse-batch-1"),
        (bool_count, "checks"),
        (zero_lead, "min_lead"),
        (integer_load, "three nonnegative floats"),
        (short_run, "fit inside a run"),
        (extra_field, "report fields"),
        (measured_flag, "host timer"),
        (allocator, "allocator readings"),
        (cpu_allocator, "no allocator readings"),
        (skipped, "known reason"),
        (reordered, "cpu-shared-system-prompt-no-reuse-batch-1: pass 0"),
        (summary_row, "summary"),
        (method_text, "method"),
        (environment_path, "short token"),
        (prompt_count, "workload shared-system-prompt"),
        (rotation, "breaks the rotation"),
    ],
)
def test_a_resealed_edit_fails_its_rebuild(report, edit, message):
    with pytest.raises(RadixServeVerificationError, match=message):
        verify_report(resealed(report, edit))


def test_the_scope_names_the_fields_that_no_cpu_can_recompute(report):
    scope = report["verification"]

    assert scope["cannot_recompute"] == list(CANNOT_RECOMPUTE)
    assert any("tick_ns" in item for item in scope["cannot_recompute"])
    assert any("allocator" in item for item in scope["cannot_recompute"])
    assert any("trie" in item for item in scope["recomputed"])


def test_a_saved_report_loads_back_and_a_reformatted_one_does_not(report, tmp_path):
    path = tmp_path / "report.json"
    summary = save_report(path, report)

    assert path.read_bytes() == canonical_json_bytes(report) + b"\n"
    loaded, again = load_report(path)
    assert loaded == report and again == summary
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    with pytest.raises(RadixServeVerificationError, match="not canonical"):
        load_report(path)


def test_the_loader_refuses_a_link_and_bad_json(report, tmp_path):
    path = tmp_path / "report.json"
    save_report(path, report)
    link = tmp_path / "link.json"
    os.symlink(path, link)

    with pytest.raises(RadixServeError):
        load_report(link)
    bad = tmp_path / "bad.json"
    bad.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(RadixServeError):
        load_report(bad)


def test_save_refuses_a_tampered_report_and_writes_nothing(report, tmp_path):
    path = tmp_path / "report.json"

    with pytest.raises(RadixServeVerificationError):
        save_report(path, resealed(report, slope))
    assert not path.exists()


def test_the_verifier_runs_where_torch_cannot_be_imported(report, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    code = (
        "import json, os, sys; sys.modules['torch'] = None; del os.getloadavg; "
        "from ai_journey.radix_serve_verify import verify_report; "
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
    assert result.stdout.strip() == report[DIGEST_FIELD]


def test_a_real_cpu_report_verifies_as_a_measurement():
    config = small_config()
    real = measure_report(config)

    summary = verify_report(real, config=config)

    assert summary["measured"] is True
    assert summary["scope"] == "local_engine_this_host"
    assert summary["checked_sequences"] == 24 * 4 * 4
    assert summary["mismatched_sequences"] == 0
