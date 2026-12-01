"""Tests of the independent CPU verifier of Day 86 reports, with tamper cases."""

import ast
import copy
import json
from pathlib import Path

import pytest

from ai_journey import paged_kv_blocks, paged_kv_report, paged_kv_verify
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.paged_kv_blocks import PagedKVError
from ai_journey.paged_kv_config import load_config, parse_config
from ai_journey.paged_kv_report import DIGEST_FIELD, build_report, seal_report
from ai_journey.paged_kv_verify import (
    PagedKVVerificationError,
    load_report,
    verify_report,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-86-paged-kv.json")


@pytest.fixture(scope="module")
def sealed():
    return seal_report(build_report(CONFIG))


def reseal(report):
    return seal_report({k: v for k, v in report.items() if k != DIGEST_FIELD})


def test_the_pinned_report_verifies_with_and_without_its_config(sealed):
    assert verify_report(sealed, config=CONFIG) == CONFIG
    assert verify_report(sealed) == CONFIG
    # A report read back from canonical bytes returns an equal config.
    assert verify_report(json.loads(canonical_json_bytes(sealed))) == CONFIG


def test_load_report_needs_canonical_bytes(tmp_path, sealed):
    path = tmp_path / "report.json"
    path.write_bytes(canonical_json_bytes(sealed) + b"\n")
    assert load_report(path, config=CONFIG)[DIGEST_FIELD] == sealed[DIGEST_FIELD]

    path.write_bytes(canonical_json_bytes(sealed))
    with pytest.raises(PagedKVVerificationError, match="canonical"):
        load_report(path)
    path.write_bytes(b"[1]\n")
    with pytest.raises(PagedKVVerificationError, match="object"):
        load_report(path)
    path.write_bytes(b'{"a": 1, "a": 2}\n')
    with pytest.raises(PagedKVVerificationError):
        load_report(path)
    with pytest.raises(PagedKVError, match="report"):
        load_report(tmp_path / "missing.json")


def example(report, name):
    return next(item for item in report["examples"] if item["name"] == name)


def run(report, key, mode):
    return next(
        item
        for item in report["simulation"]["runs"]
        if (item["set"], item["mode"]) == (key, mode)
    )


def row(report, key, scheme):
    return next(
        item
        for item in report["waste"]
        if (item["set"], item["scheme"]) == (key, scheme)
    )


def rehash_seed(report, seed):
    """Change a valid config field and its digest, so only derived data differ."""

    report["config"]["synthetic"]["seed"] = seed
    report["config_sha256"] = canonical_sha256(report["config"])


TAMPERS = {
    "boundary_claims_vllm": (
        lambda r: r["evidence_boundary"].__setitem__("vllm_run", True),
        "evidence_boundary",
    ),
    "boundary_statement": (
        lambda r: r["evidence_boundary"].__setitem__(
            "statement", r["evidence_boundary"]["statement"] + " vLLM ran."
        ),
        "evidence_boundary",
    ),
    "config_status_measured": (
        lambda r: r["config"]["model"]["layers"].__setitem__("status", "measured"),
        "embedded config is invalid",
    ),
    "config_seed": (
        lambda r: r["config"]["synthetic"].__setitem__("seed", 87),
        "config_sha256",
    ),
    "config_digest": (
        lambda r: r.__setitem__("config_sha256", "0" * 64),
        "config_sha256",
    ),
    "config_seed_rehashed": (lambda r: rehash_seed(r, 87), "length_sets"),
    "rule_text": (
        lambda r: r["rules"].__setitem__("waste", "Paging wastes nothing."),
        "rules",
    ),
    "figure_6_block": (
        lambda r: example(r, "figure-6")["steps"][2]["tables"][0]["entries"][
            2
        ].__setitem__("physical", 4),
        "examples",
    ),
    "figure_8_no_copy": (
        lambda r: example(r, "figure-8")["steps"][1]["result"].__setitem__(
            "copied_from", None
        ),
        "examples",
    ),
    "figure_9_refcount": (
        lambda r: example(r, "figure-9")["final"]["refcounts"][0].__setitem__(
            "refcount", 3
        ),
        "examples",
    ),
    "swap_free_list": (
        lambda r: example(r, "preempt-swap")["steps"][7]["free_list"].reverse(),
        "examples",
    ),
    "float_bytes": (
        lambda r: r["derivation"]["kv_bytes_per_token"].__setitem__("bytes", 819200.0),
        "derivation",
    ),
    "slots": (
        lambda r: r["derivation"]["budget"].__setitem__("slots", 14648),
        "derivation",
    ),
    "lengths_digest": (
        lambda r: r["length_sets"][1].__setitem__("lengths_sha256", "f" * 64),
        "length_sets",
    ),
    "length_mean": (
        lambda r: r["length_sets"][3]["output_tokens"]["mean"].__setitem__(
            "decimal", "58.000000"
        ),
        "length_sets",
    ),
    "batch": (
        lambda r: row(r, "sharegpt-mean", "paged-16").__setitem__("batch", 31),
        "waste",
    ),
    "share": (
        lambda r: row(r, "alpaca-mean", "contiguous-2048")["shares"][
            "internal"
        ].__setitem__("decimal", "0.573000"),
        "waste",
    ),
    "limited_by": (
        lambda r: row(r, "alpaca-synthetic", "paged-8").__setitem__(
            "limited_by", "requests"
        ),
        "waste",
    ),
    "figure_3_internal": (
        lambda r: r["figure_3"][0].__setitem__("internal", 2037),
        "figure_3",
    ),
    "figure_3_bool": (
        lambda r: r["figure_3"][1].__setitem__("generated_tokens", True),
        "figure_3",
    ),
    "swap_outs": (
        lambda r: run(r, "sharegpt-synthetic", "swap")["summary"].__setitem__(
            "swap_outs", 74
        ),
        "simulation",
    ),
    "peak_cpu": (
        lambda r: run(r, "alpaca-synthetic", "swap")["summary"].__setitem__(
            "peak_cpu_blocks", 983
        ),
        "simulation",
    ),
    "utilization": (
        lambda r: run(r, "alpaca-synthetic", "recompute")[
            "slot_utilization"
        ].__setitem__("decimal", "0.963000"),
        "simulation",
    ),
    "summary": (
        lambda r: r["summary"].__setitem__("verified_sequences", 1215),
        "summary",
    ),
    "kind": (lambda r: r.__setitem__("kind", "vllm_measurement"), "kind"),
    "schema": (lambda r: r.__setitem__("schema_version", "1"), "schema_version"),
}


@pytest.mark.parametrize(("tamper", "message"), TAMPERS.values(), ids=list(TAMPERS))
def test_a_resealed_tampered_report_fails_verification(sealed, tamper, message):
    report = copy.deepcopy(sealed)
    tamper(report)
    with pytest.raises(PagedKVVerificationError, match=message):
        verify_report(reseal(report))


def test_an_unresealed_change_breaks_the_seal(sealed):
    report = copy.deepcopy(sealed)
    report["summary"]["preemptions"] += 1

    with pytest.raises(PagedKVVerificationError, match="digest"):
        verify_report(report)


def test_a_report_from_another_config_is_refused(sealed):
    raw = CONFIG.to_mapping()
    raw["synthetic"]["requests"] = 600
    other = parse_config(raw)
    report = seal_report(build_report(other))

    assert verify_report(report) == other
    with pytest.raises(PagedKVVerificationError, match="not built from this config"):
        verify_report(report, config=CONFIG)


def test_a_run_that_names_more_requests_than_it_ran_is_refused(monkeypatch):
    raw = CONFIG.to_mapping()
    raw["synthetic"]["requests"] = 64
    short = parse_config(raw)
    # A lab with no request check runs 64 draws and records 96 and 512. The
    # lab stays that way during the check, so only the verifier can refuse.
    monkeypatch.setattr(
        paged_kv_report,
        "run_shapes",
        lambda lengths, count: lengths.shapes[:count],
        raising=False,
    )
    report = seal_report(build_report(short))
    runs = report["simulation"]["runs"]
    assert [run["requests"] for run in runs] == [96, 96, 512, 512]
    assert {run["summary"]["sequences"] for run in runs} == {64}

    with pytest.raises(PagedKVVerificationError, match="simulation needs 96"):
        verify_report(report)


def test_a_report_that_differs_only_from_a_rebuild_is_refused(sealed, monkeypatch):
    unsealed = {key: value for key, value in sealed.items() if key != DIGEST_FIELD}
    monkeypatch.setattr(
        paged_kv_verify, "build_report", lambda config: {**unsealed, "figure_3": []}
    )

    with pytest.raises(PagedKVVerificationError, match="fresh build"):
        verify_report(sealed)


def test_a_bug_in_the_lab_block_manager_is_caught_by_the_replay(monkeypatch):
    # A manager that never copies a shared last block writes into it in place.
    original = paged_kv_blocks.BlockManager.append

    def no_copy(self, sequence, token):
        table = self._tables[sequence]
        if (
            self._lengths[sequence] % self.block_size
            and self._gpu.refcount[table[-1]] > 1
        ):
            self._gpu.slots[table[-1]].append(token)
            self._lengths[sequence] += 1
            return paged_kv_blocks.AppendResult(
                sequence, self._lengths[sequence] - 1, table[-1], None, None
            )
        return original(self, sequence, token)

    monkeypatch.setattr(paged_kv_blocks.BlockManager, "append", no_copy)
    monkeypatch.setattr(paged_kv_blocks.BlockManager, "check", lambda self: None)
    report = seal_report(build_report(CONFIG))
    monkeypatch.undo()

    with pytest.raises(PagedKVVerificationError, match="examples"):
        verify_report(report)


def test_the_verifier_refuses_bad_inputs(sealed):
    with pytest.raises(PagedKVVerificationError, match="schema"):
        verify_report([sealed])
    with pytest.raises(PagedKVVerificationError, match="schema"):
        verify_report({**sealed, "extra": 1})
    missing = dict(sealed)
    missing.pop("figure_3")
    with pytest.raises(PagedKVVerificationError, match="schema"):
        verify_report(missing)
    with pytest.raises(TypeError):
        verify_report(sealed, config=CONFIG.to_mapping())
    broken = copy.deepcopy(dict(sealed))
    broken["examples"] = "none"
    with pytest.raises(PagedKVVerificationError):
        verify_report(reseal(broken))


def test_the_verifier_does_not_import_the_lab_computations():
    tree = ast.parse(
        (ROOT / "src/ai_journey/paged_kv_verify.py").read_text(encoding="utf-8")
    )
    imports = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imports.setdefault(node.module, set()).update(a.name for a in node.names)

    for module in ("paged_kv_scheduler", "paged_kv_waste", "paged_kv_workload"):
        assert module not in imports
    assert imports["paged_kv_blocks"] == {"PagedKVError"}
    assert imports["paged_kv_examples"] == {"EXAMPLES"}
    assert imports["paged_kv_config"] == {"PagedKVConfig", "parse_config"}
