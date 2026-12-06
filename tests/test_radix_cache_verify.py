"""Tests of the independent CPU verifier of Day 89 reports, with tamper cases."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_journey import radix_cache_tree, radix_cache_verify
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.prefix_cache_blocks import PrefixCacheError
from ai_journey.radix_cache_config import load_config, parse_config, read_workloads
from ai_journey.radix_cache_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    build_report,
    seal_report,
)
from ai_journey.radix_cache_verify import (
    RadixCacheVerificationError,
    load_report,
    verify_report,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-89-radix-cache.json"
CONFIG = load_config(PATH)
REFERENCE = read_workloads(CONFIG, PATH.parent)[0]


@pytest.fixture(scope="module")
def sealed():
    return seal_report(build_report(CONFIG, REFERENCE))


def reseal(report):
    return seal_report({k: v for k, v in report.items() if k != DIGEST_FIELD})


def repin(report):
    """Pin the embedded Day 87 content again, as a crafted report would."""

    pin = canonical_sha256(report["references"]["workloads"]["content"])
    report["references"]["workloads"]["sha256"] = pin
    report["config"]["workloads"]["sha256"] = pin
    report["config_sha256"] = canonical_sha256(report["config"])


def test_the_pinned_report_verifies_alone_and_against_its_files(sealed):
    assert verify_report(sealed) == CONFIG
    assert verify_report(sealed, config=CONFIG, reference=REFERENCE) == CONFIG


def test_load_report_needs_canonical_bytes(tmp_path, sealed):
    path = tmp_path / "report.json"
    path.write_bytes(canonical_json_bytes(sealed) + b"\n")
    assert load_report(path)[DIGEST_FIELD] == sealed[DIGEST_FIELD]

    path.write_bytes(canonical_json_bytes(sealed))
    with pytest.raises(RadixCacheVerificationError, match="canonical"):
        load_report(path)
    with pytest.raises(PrefixCacheError, match="report"):
        load_report(tmp_path / "missing.json")


def edit(path, value):
    def apply(report):
        target = report
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value(target[path[-1]]) if callable(value) else value

    return apply


def config_cost(report):
    report["config"]["costs"]["decode_microseconds_per_token"]["value"] = "400"
    report["config_sha256"] = canonical_sha256(report["config"])


def config_invalid(report):
    report["config"]["costs"]["decode_microseconds_per_token"]["value"] = "0"


def day87_value(report):
    report["references"]["workloads"]["content"]["cache"]["max_running"] = 7


def day87_repinned(report):
    day87_value(report)
    repin(report)


def day87_loader(report):
    # The runs never read the statement, so every recomputed section matches.
    # Only the Day 87 loader refuses a statement this long.
    report["references"]["workloads"]["content"]["statement"] = "x" * 700
    repin(report)


TAMPERS = (
    (edit(("evidence_boundary", "sglang_used"), True), r"evidence_boundary\.sglang"),
    (
        edit(("evidence_boundary", "statement"), lambda s: s + " SGLang ran."),
        r"evidence_boundary\.statement",
    ),
    (config_cost, r"schedule\.costs_microseconds"),
    (config_invalid, "embedded config is invalid"),
    (edit(("config_sha256",), "0" * 64), "config_sha256"),
    (day87_value, r"references\.workloads content"),
    (
        edit(("references", "workloads", "sha256"), "1" * 64),
        r"references\.workloads is not the file and digest",
    ),
    (day87_repinned, r"compare\.runs\[0\]\.max_running"),
    (day87_loader, "cannot feed the runs.*600"),
    (edit(("rules", "evict"), "Evict any node."), r"rules\.evict"),
    (edit(("tree_example", "steps", 7, "tree"), "1-6{11-14}"), r"steps\[7\]\.tree"),
    (edit(("tree_example", "steps", 6, "splits"), []), r"steps\[6\]\.splits"),
    (edit(("tree_example", "steps", 9, "evicted"), []), r"steps\[9\]\.evicted"),
    (edit(("tree_example", "hit_rate", "decimal"), "0.5"), r"tree_example\.hit_rate"),
    (
        edit(("cases", 0, "sides", 0, "hit_tokens"), [0, 6]),
        r"cases\[0\]\.sides\[0\]\.hit_tokens",
    ),
    (
        edit(("cases", 1, "sides", 1, "kv_matches_cold_run"), 1),
        r"cases\[1\]\.sides\[1\]\.kv_matches_cold_run",
    ),
    (edit(("case_sides",), ["block-16"]), "case_sides"),
    (
        edit(("compare", "runs", 2, "hit_tokens"), lambda v: v + 1),
        r"compare\.runs\[2\]\.hit_tokens",
    ),
    (
        edit(("compare", "runs", 3, "peak_cached_tokens"), float),
        r"compare\.runs\[3\]\.peak_cached_tokens",
    ),
    (
        edit(("compare", "runs", 4, "kv_content_sha256"), "3" * 64),
        r"compare\.runs\[4\]\.kv_content_sha256",
    ),
    (
        edit(("compare", "runs", 5, "evicted_tokens"), lambda v: v - 1),
        r"compare\.runs\[5\]\.evicted_tokens",
    ),
    (
        edit(
            ("schedule", "runs", 5, "output_tokens_per_simulated_second", "decimal"),
            "1.000000",
        ),
        r"schedule\.runs\[5\]\.output_tokens_per_simulated_second\.decimal",
    ),
    (
        edit(("schedule", "runs", 6, "max_wait_steps"), lambda v: v + 1),
        r"schedule\.runs\[6\]\.max_wait_steps",
    ),
    (
        edit(("schedule", "theorem", "orders", 0, "reaches_bound"), True),
        r"schedule\.theorem\.orders\[0\]\.reaches_bound",
    ),
    (
        edit(("schedule", "theorem", "edge_tokens_bound"), 191),
        r"schedule\.theorem\.edge_tokens_bound",
    ),
    (
        edit(("schedule", "starvation", 1, "cold_wait_steps"), 4),
        r"schedule\.starvation\[1\]\.cold_wait_steps",
    ),
    (
        edit(("summary", "lspf_against_fcfs", "radix-finish", "fewer_hits"), 0),
        r"summary\.lspf_against_fcfs",
    ),
    (edit(("kind",), "prefix_cache_disaggregation_model"), "kind"),
)


@pytest.mark.parametrize(("tamper", "message"), TAMPERS)
def test_a_resealed_tampered_report_fails_verification(sealed, tamper, message):
    report = copy.deepcopy(sealed)
    tamper(report)

    with pytest.raises(RadixCacheVerificationError, match=message):
        verify_report(reseal(report))


def test_an_unresealed_change_breaks_the_seal(sealed):
    report = copy.deepcopy(sealed)
    report["compare"]["runs"][0]["hit_tokens"] += 1

    with pytest.raises(RadixCacheVerificationError, match="digest"):
        verify_report(report)


def test_a_report_from_another_config_or_another_day_87_file_is_refused(sealed):
    other = copy.deepcopy(sealed["config"])
    other["name"] = "another-lab"
    with pytest.raises(RadixCacheVerificationError, match="not built from this"):
        verify_report(sealed, config=parse_config(other))

    reference = copy.deepcopy(REFERENCE)
    reference["content"]["name"] = "another-day-87"
    with pytest.raises(RadixCacheVerificationError, match=r"references\.workloads"):
        verify_report(sealed, reference=reference)


def test_a_report_that_differs_only_from_a_rebuild_is_refused(sealed, monkeypatch):
    monkeypatch.setattr(
        radix_cache_verify, "build_report", lambda config, ref: {"kind": "other"}
    )

    with pytest.raises(RadixCacheVerificationError, match="fresh build"):
        verify_report(copy.deepcopy(sealed))


def test_a_report_that_its_inputs_cannot_rebuild_is_rejected(sealed, monkeypatch):
    def refuse(config, reference):
        raise PrefixCacheError("the Day 87 loader refuses this grid")

    monkeypatch.setattr(radix_cache_verify, "build_report", refuse)

    with pytest.raises(RadixCacheVerificationError, match="do not rebuild"):
        verify_report(copy.deepcopy(sealed))


def test_the_verifier_catches_an_eviction_order_bug_that_keeps_kv_correct(
    monkeypatch,
):
    # Evict the most recently used leaf first. Every run still reads cold-run
    # KV, so the build passes its own checks, but the evictions change.
    def heapify(heap):
        heap.sort(reverse=True)

    def heappush(heap, item):
        heap.append(item)
        heap.sort(reverse=True)

    def heappop(heap):
        return heap.pop(0)

    fake = SimpleNamespace(heapify=heapify, heappush=heappush, heappop=heappop)
    monkeypatch.setattr(radix_cache_tree, "heapq", fake)
    broken = seal_report(build_report(CONFIG, REFERENCE))
    monkeypatch.undo()

    assert broken["summary"]["compare_runs_matching_cold_kv"] == 36
    with pytest.raises(RadixCacheVerificationError, match=r"tree_example\.evicted"):
        verify_report(broken)


def test_the_verifier_refuses_bad_inputs(sealed):
    with pytest.raises(RadixCacheVerificationError, match="schema"):
        verify_report({"kind": "radix_cache_scheduling_model"})
    with pytest.raises(RadixCacheVerificationError, match="schema"):
        verify_report([sealed])
    with pytest.raises(TypeError):
        verify_report(sealed, config=CONFIG.to_mapping())
    assert dict(EVIDENCE_BOUNDARY) == sealed["evidence_boundary"]


def test_the_verifier_uses_no_model_code_of_the_lab():
    tree = ast.parse(Path(radix_cache_verify.__file__).read_text(encoding="utf-8"))
    imported = {
        (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level == 1
        for alias in node.names
    }
    lab = {item for item in imported if item[0].startswith("radix_cache_")}

    assert lab == {
        ("radix_cache_config", "RadixCacheConfig"),
        ("radix_cache_config", "parse_config"),
        ("radix_cache_report", "DIGEST_FIELD"),
        ("radix_cache_report", "EVIDENCE_BOUNDARY"),
        ("radix_cache_report", "REPORT_KIND"),
        ("radix_cache_report", "SCHEMA_VERSION"),
        ("radix_cache_report", "build_report"),
        ("radix_cache_report", "rule_mapping"),
        ("radix_cache_report", "seal_report"),
        ("radix_cache_tree", "RadixCacheError"),
    }


def test_the_verifier_states_the_liveness_rule_that_its_path_search_needs():
    # An eviction removes a leaf. A live node keeps each ancestor alive, but a
    # descendant can go first. The binary search of a path needs the first fact.
    doc = " ".join(radix_cache_verify.__doc__.split())
    assert "a node lives only while its ancestors live" in doc
    assert "while its descendants live" not in doc

    model = radix_cache_verify._Radix(8)
    model.private = 5
    model.insert((1, 2, 3, 4, 5), 5)
    model.match("a", (1, 2))
    assert model.evict(1) == ["3-5"]
    alive = [node for node in range(1, len(model.up)) if model.alive[node]]
    assert alive == [1, 2]
    assert all(model.alive[model.up[node]] for node in alive)
