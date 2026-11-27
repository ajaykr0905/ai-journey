"""Tests of the independent CPU verifier of Day 83 reports, with tamper cases."""

import copy
from pathlib import Path

import pytest

from ai_journey import collective_verify
from ai_journey.collective_config import load_config, parse_config
from ai_journey.collective_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    build_report,
    seal_report,
)
from ai_journey.collective_schedule import CollectiveError
from ai_journey.collective_verify import (
    CollectiveVerificationError,
    load_report,
    verify_report,
)
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-83-collective-model.json")


@pytest.fixture(scope="module")
def sealed():
    return seal_report(build_report(CONFIG))


def reseal(report):
    return seal_report({k: v for k, v in report.items() if k != DIGEST_FIELD})


def test_the_pinned_report_verifies_with_and_without_its_config(sealed):
    assert verify_report(sealed, config=CONFIG) == CONFIG
    assert verify_report(sealed) == CONFIG


def test_load_report_needs_canonical_bytes(tmp_path, sealed):
    path = tmp_path / "report.json"
    path.write_bytes(canonical_json_bytes(sealed) + b"\n")
    assert load_report(path, config=CONFIG)[DIGEST_FIELD] == sealed[DIGEST_FIELD]

    path.write_bytes(canonical_json_bytes(sealed))
    with pytest.raises(CollectiveVerificationError, match="canonical"):
        load_report(path)
    with pytest.raises(CollectiveError, match="report"):
        load_report(tmp_path / "missing.json")


def case(report, algorithm, ranks, elements):
    for item in report["simulation"]["cases"]:
        if (item["algorithm"], item["ranks"], item["elements"]) == (
            algorithm,
            ranks,
            elements,
        ):
            return item
    raise AssertionError("no such case")


def a100_two_nodes(report):
    return report["prediction"]["placements"][1]


def tamper_boundary(report):
    report["evidence_boundary"]["nccl_used"] = True


def tamper_statement(report):
    report["evidence_boundary"]["statement"] += " NCCL ran."


def tamper_config_status(report):
    report["config"]["systems"][0]["ports_per_node"]["status"] = "measured"


def tamper_config_value(report):
    # A valid config: 16 HDR ports would double the network rate of a node.
    report["config"]["systems"][0]["ports_per_node"]["value"] = 16
    report["config_sha256"] = canonical_sha256(report["config"])


def tamper_config_digest(report):
    report["config_sha256"] = "0" * 64


def tamper_rule(report):
    report["rules"]["cost"] = "time = steps x alpha."


def tamper_counts(report):
    case(report, "ring", 8, 97)["counts"]["critical_bytes"] -= 4


def tamper_formula(report):
    case(report, "double_tree", 9, 31)["formula"]["steps"] = 6


def tamper_ranks_matching(report):
    case(report, "tree", 12, 64)["check"]["ranks_matching_sum"] -= 1


def tamper_sum_digest(report):
    case(report, "tree", 5, 7)["check"]["sum_sha256"] = "1" * 64


def tamper_example(report):
    report["examples"][0]["steps"][0]["transfers"][0]["chunk"] = 1


def tamper_example_load(report):
    report["examples"][2]["steps"][0]["critical_bytes"] += 4


def tamper_roles(report):
    report["trees"][1]["roles"]["blog_statement_holds"] = True


def tamper_fanout(report):
    report["trees"][7]["fanout_sum"] += 1


def tamper_crossover(report):
    report["cost"]["nvlink_sweeps"][0]["crossovers"][13]["message_bytes"]["decimal"] = (
        "1.000000"
    )


def tamper_coefficient(report):
    report["cost"]["rows"][0]["bandwidth_coefficient"]["numerator"] = 2


def tamper_metric(report):
    report["metrics"][3]["ring_send_factor"]["numerator"] += 1


def tamper_time(report):
    entry = a100_two_nodes(report)["messages"][20]["algorithms"][0]
    entry["time_microseconds"]["decimal"] = "5000.000000"


def tamper_fastest(report):
    a100_two_nodes(report)["messages"][0]["fastest"] = "ring"


def tamper_measured(report):
    report["prediction"]["measured"] = True


def tamper_summary(report):
    report["summary"]["cases_matching_numpy_sum"] -= 1


@pytest.mark.parametrize(
    ("tamper", "message"),
    (
        (tamper_boundary, r"evidence_boundary\.nccl_used"),
        (tamper_statement, r"evidence_boundary\.statement"),
        (tamper_config_status, "embedded config is invalid"),
        (tamper_config_value, r"prediction\.placements\[1\]"),
        (tamper_config_digest, "config_sha256"),
        (tamper_rule, r"rules\.cost"),
        (tamper_counts, r"simulation\.cases\[\d+\]\.counts\.critical_bytes"),
        (tamper_formula, r"simulation\.cases\[\d+\]\.formula\.steps"),
        (tamper_ranks_matching, r"check\.ranks_matching_sum"),
        (tamper_sum_digest, r"check\.sum_sha256"),
        (tamper_example, r"examples\[0\]\.steps\[0\]\.transfers\[0\]\.chunk"),
        (tamper_example_load, r"examples\[2\]\.steps\[0\]\.critical_bytes"),
        (tamper_roles, r"trees\[1\]\.roles\.blog_statement_holds"),
        (tamper_fanout, r"trees\[7\]\.fanout_sum"),
        (tamper_crossover, r"cost\.nvlink_sweeps\[0\]\.crossovers\[13\]"),
        (tamper_coefficient, r"cost\.rows\[0\]\.bandwidth_coefficient"),
        (tamper_metric, r"metrics\[3\]\.ring_send_factor"),
        (tamper_time, r"time_microseconds\.decimal"),
        (tamper_fastest, r"messages\[0\]\.fastest"),
        (tamper_measured, r"prediction\.measured"),
        (tamper_summary, r"summary\.cases_matching_numpy_sum"),
    ),
)
def test_a_resealed_tampered_report_fails_verification(sealed, tamper, message):
    report = copy.deepcopy(sealed)
    tamper(report)

    with pytest.raises(CollectiveVerificationError, match=message):
        verify_report(reseal(report))


def test_an_unresealed_change_breaks_the_seal(sealed):
    report = copy.deepcopy(sealed)
    tamper_counts(report)

    with pytest.raises(CollectiveVerificationError, match="digest"):
        verify_report(report)


def test_a_report_from_another_config_is_refused(sealed):
    other = copy.deepcopy(sealed["config"])
    other["name"] = "another-model"

    with pytest.raises(CollectiveVerificationError, match="not built from this"):
        verify_report(sealed, config=parse_config(other))


def test_a_report_that_differs_only_from_a_rebuild_is_refused(sealed, monkeypatch):
    # The last check compares the report with a fresh build of its config.
    report = copy.deepcopy(sealed)
    monkeypatch.setattr(
        collective_verify, "build_report", lambda config: {"kind": "other"}
    )

    with pytest.raises(CollectiveVerificationError, match="fresh build"):
        verify_report(report)


def test_the_verifier_refuses_bad_inputs(sealed):
    with pytest.raises(CollectiveVerificationError, match="schema"):
        verify_report({"kind": "collective_allreduce_model"})
    with pytest.raises(CollectiveVerificationError, match="schema"):
        verify_report([sealed])
    with pytest.raises(TypeError):
        verify_report(sealed, config=CONFIG.to_mapping())
    report = copy.deepcopy(sealed)
    report["kind"] = "triton_flash_attention"
    with pytest.raises(CollectiveVerificationError, match="kind"):
        verify_report(reseal(report))
    assert dict(EVIDENCE_BOUNDARY) == sealed["evidence_boundary"]
