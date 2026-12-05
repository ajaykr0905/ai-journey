"""Tests of the independent CPU verifier of Day 88 reports, with tamper cases."""

import copy
from pathlib import Path

import pytest

from ai_journey import spec_theory_simulation, spec_theory_verify
from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.spec_theory_config import SpecTheoryError, parse_config
from ai_journey.spec_theory_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    build_from_file,
    build_report,
    seal_report,
)
from ai_journey.spec_theory_verify import (
    SpecTheoryVerificationError,
    load_report,
    verify_report,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-88-spec-theory.json"
CONFIG, REFERENCES, REPORT = build_from_file(PATH)


@pytest.fixture(scope="module")
def sealed():
    return seal_report(REPORT)


def reseal(report):
    return seal_report({k: v for k, v in report.items() if k != DIGEST_FIELD})


def test_the_pinned_report_verifies_alone_and_against_its_files(sealed):
    assert verify_report(sealed) == CONFIG
    assert verify_report(sealed, config=CONFIG, references=REFERENCES) == CONFIG


def test_load_report_needs_canonical_bytes(tmp_path, sealed):
    path = tmp_path / "report.json"
    path.write_bytes(canonical_json_bytes(sealed) + b"\n")
    assert load_report(path)[DIGEST_FIELD] == sealed[DIGEST_FIELD]

    path.write_bytes(canonical_json_bytes(sealed))
    with pytest.raises(SpecTheoryVerificationError, match="canonical"):
        load_report(path)
    path.write_bytes(b"[1, 2]\n")
    with pytest.raises(SpecTheoryVerificationError, match="JSON object"):
        load_report(path)
    with pytest.raises(SpecTheoryError, match="report"):
        load_report(tmp_path / "missing.json")


def tamper_boundary(report):
    report["evidence_boundary"]["vllm_used"] = True


def tamper_statement(report):
    report["evidence_boundary"]["statement"] += " A GPU ran."


def tamper_config_value(report):
    # A valid config: another seed changes every draw.
    report["config"]["simulation"]["seed"] = 89
    report["config_sha256"] = canonical_sha256(report["config"])


def tamper_config_invalid(report):
    report["config"]["simulation"]["steps"] = 1


def tamper_config_digest(report):
    report["config_sha256"] = "0" * 64


def tamper_reference_content(report):
    device = report["references"]["devices"]["content"]["devices"][1]
    device["memory_bandwidth_gb_per_second"]["value"] = "3360"


def tamper_reference_pin(report):
    report["references"]["model_plan"]["sha256"] = "1" * 64


def tamper_rule(report):
    report["rules"]["cost"] = "gain = E(k, alpha) / (k c + 1) at every batch size"


def tamper_tokens(report):
    report["acceptance"]["tokens"][0]["tokens_per_step"][0]["decimal"] = "1.600000"


def tamper_best_k(report):
    report["acceptance"]["gains"][8]["cells"][0]["best_draft_tokens"] = 12


def tamper_pays_as_int(report):
    report["acceptance"]["gains"][0]["cells"][0]["speculation_pays"] = 1


def tamper_searched_as_float(report):
    cell = report["acceptance"]["gains"][2]["cells"][3]
    cell["searched_up_to"] = float(cell["searched_up_to"])


def tamper_break_even(report):
    report["acceptance"]["break_even"][1]["break_even_alpha"][2]["numerator"] += 1


def tamper_pattern(report):
    report["acceptance"]["patterns"][5]["tokens_law"][1]["denominator"] *= 2


def tamper_table_4_flag(report):
    report["paper"]["table_4"]["rows"][4]["expected_within_rounding"] = True


def tamper_table_1_model(report):
    report["paper"]["table_1"]["rows"][2]["speed_model"]["decimal"] = "2.450000"


def tamper_draws(report):
    report["simulation"]["cells"][3]["tokens"] += 1


def tamper_first_tokens(report):
    counts = report["simulation"]["cells"][10]["first_token_counts"]
    counts[0], counts[1] = counts[1], counts[0]


def tamper_bound_flag(report):
    report["simulation"]["cells"][7]["mean_within_bound"] = 1


def tamper_case_output(report):
    report["sampling"]["cases"][1]["draws"][0]["output"]["decimal"] = "0.400000"


def tamper_case_acceptance(report):
    report["sampling"]["cases"][3]["acceptance"]["numerator"] = 1


def tamper_case_paths(report):
    report["sampling"]["cases"][0]["paths"] = 7


def tamper_cost_time(report):
    report["cost"]["rows"][0]["decode_ms"]["decimal"] = "6.000000"


def tamper_cost_verdict(report):
    report["cost"]["rows"][5]["choices"][1]["verdict"] = "speculate"


def tamper_plan_point(report):
    report["cost"]["rows"][4]["plan_point"]["verdict"] = "speculate"


def tamper_cost_measured(report):
    report["cost"]["measured"] = True


def tamper_cost_input(report):
    report["cost"]["inputs"]["devices"][1]["peak_tflops"]["numerator"] *= 2


def tamper_cost_null(report):
    row = report["cost"]["rows"][5]["choices"][0]
    row["verify_ratio"] = {"numerator": 1, "denominator": 1, "decimal": "1.000000"}


def tamper_cost_summary(report):
    report["cost"]["summary"][0]["first_batch_where_it_stops"] = 512


def tamper_summary(report):
    report["summary"]["cost_rows"] -= 1


def repin_plan(report):
    plan = report["references"]["model_plan"]["content"]
    pin = canonical_sha256(plan)
    report["references"]["model_plan"]["sha256"] = pin
    report["config"]["cost"]["references"]["model_plan"]["sha256"] = pin
    report["config_sha256"] = canonical_sha256(report["config"])


def tamper_plan_loader(report):
    # The cost model never reads request_lengths, so every recomputed section
    # still matches. Only the Day 61 loader refuses the plan when the lab
    # rebuilds the report.
    report["references"]["model_plan"]["content"]["request_lengths"] = "16 requests"
    repin_plan(report)


def tamper_draft_room(report):
    # The verifier's own cost model has no KV room check, so these sections
    # match it. A 36B draft leaves no KV room, so the lab refuses to rebuild.
    report["config"]["cost"]["draft"]["parameter_count"] = 36 * 10**9
    report["config_sha256"] = canonical_sha256(report["config"])
    report["cost"] = spec_theory_verify._expected_cost(
        report["config"], report["references"]
    )
    report["summary"] = spec_theory_verify._expected_summary(
        report["acceptance"],
        report["paper"],
        report["simulation"],
        report["sampling"]["cases"],
        report["cost"],
    )


@pytest.mark.parametrize(
    ("tamper", "message"),
    (
        (tamper_boundary, r"evidence_boundary\.vllm_used"),
        (tamper_statement, r"evidence_boundary\.statement"),
        (tamper_config_value, r"simulation\.cells\[0\]\."),
        (tamper_config_invalid, "embedded config is invalid"),
        (tamper_config_digest, "config_sha256"),
        (tamper_reference_content, r"references\.devices content"),
        (tamper_reference_pin, r"references\.model_plan is not the file"),
        (tamper_rule, r"rules\.cost"),
        (tamper_tokens, r"acceptance\.tokens\[0\]\.tokens_per_step\[0\]\.decimal"),
        (tamper_best_k, r"acceptance\.gains\[8\]\.cells\[0\]\.best_draft_tokens"),
        (tamper_pays_as_int, r"gains\[0\]\.cells\[0\]\.speculation_pays"),
        (tamper_searched_as_float, r"gains\[2\]\.cells\[3\]\.searched_up_to"),
        (tamper_break_even, r"break_even\[1\]\.break_even_alpha\[2\]\.numerator"),
        (tamper_pattern, r"patterns\[5\]\.tokens_law\[1\]\.denominator"),
        (tamper_table_4_flag, r"table_4\.rows\[4\]\.expected_within_rounding"),
        (tamper_table_1_model, r"table_1\.rows\[2\]\.speed_model\.decimal"),
        (tamper_draws, r"simulation\.cells\[3\]\.tokens"),
        (tamper_first_tokens, r"simulation\.cells\[10\]\.first_token_counts\[0\]"),
        (tamper_bound_flag, r"simulation\.cells\[7\]\.mean_within_bound"),
        (tamper_case_output, r"sampling\.cases\[1\]\.draws\[0\]\.output\.decimal"),
        (tamper_case_acceptance, r"sampling\.cases\[3\]\.acceptance\.numerator"),
        (tamper_case_paths, r"sampling\.cases\[0\]\.paths"),
        (tamper_cost_time, r"cost\.rows\[0\]\.decode_ms\.decimal"),
        (tamper_cost_verdict, r"cost\.rows\[5\]\.choices\[1\]\.verdict"),
        (tamper_plan_point, r"cost\.rows\[4\]\.plan_point\.verdict"),
        (tamper_cost_measured, r"cost\.measured"),
        (tamper_cost_input, r"cost\.inputs\.devices\[1\]\.peak_tflops"),
        (tamper_cost_null, r"cost\.rows\[5\]\.choices\[0\]\.verify_ratio"),
        (tamper_cost_summary, r"cost\.summary\[0\]\.first_batch_where_it_stops"),
        (tamper_summary, r"summary\.cost_rows"),
        (tamper_plan_loader, "do not rebuild.*request_lengths"),
        (tamper_draft_room, "do not rebuild.*no KV room"),
    ),
)
def test_a_resealed_tampered_report_fails_verification(sealed, tamper, message):
    report = copy.deepcopy(sealed)
    tamper(report)

    with pytest.raises(SpecTheoryVerificationError, match=message):
        verify_report(reseal(report))


def test_an_unresealed_change_breaks_the_seal(sealed):
    report = copy.deepcopy(sealed)
    tamper_draws(report)

    with pytest.raises(SpecTheoryVerificationError, match="digest"):
        verify_report(report)


def test_a_report_from_another_config_or_other_files_is_refused(sealed):
    other = copy.deepcopy(sealed["config"])
    other["name"] = "another-lab"
    with pytest.raises(SpecTheoryVerificationError, match="not built from this"):
        verify_report(sealed, config=parse_config(other))

    files = copy.deepcopy(REFERENCES)
    files["devices"]["content"]["devices"][0]["sm_count"]["value"] = 107
    with pytest.raises(SpecTheoryVerificationError, match=r"references\.devices"):
        verify_report(sealed, references=files)


def test_a_report_that_differs_only_from_a_rebuild_is_refused(sealed, monkeypatch):
    # The last check compares the report with a fresh build of its config.
    monkeypatch.setattr(
        spec_theory_verify, "build_report", lambda config, refs: {"kind": "other"}
    )

    with pytest.raises(SpecTheoryVerificationError, match="fresh build"):
        verify_report(copy.deepcopy(sealed))


def verified_cost(context_tokens, draft_parameters, batch_sizes=(1,)):
    raw = copy.deepcopy(CONFIG.to_mapping())
    raw["simulation"]["steps"] = 100
    raw["cost"]["context_tokens"] = context_tokens
    raw["cost"]["batch_sizes"] = list(batch_sizes)
    raw["cost"]["draft"]["parameter_count"] = draft_parameters
    config = parse_config(raw)
    report = seal_report(build_report(config, REFERENCES))
    assert verify_report(report) == config
    return report["cost"]


def test_the_verifier_applies_the_day_61_context_and_a_slow_draft_alone():
    # Near the 32768-token context of the plan, both codes must stop the
    # search at the same k, so the verifier accepts the report.
    cost = verified_cost([256, 32765], 10**9)
    short, near = cost["rows"][:2]
    assert short["choices"][1]["best_draft_tokens"] == 5
    assert near["choices"][1]["best_draft_tokens"] == 2
    assert near["plan_point"]["verdict"] == "does-not-fit"
    assert cost["inputs"]["model_plan"]["context_tokens"] == 32768

    # A draft with more weights than the target has c > 1 at batch 1.
    (slow, _) = verified_cost([256], 8 * 10**9)["rows"]
    ratio = slow["draft_cost_ratio"]
    assert ratio["numerator"] > ratio["denominator"]
    assert [item["verdict"] for item in slow["choices"]] == ["decode", "decode"]
    assert slow["plan_point"]["verdict"] == "decode"


def test_the_verifier_gives_does_not_fit_where_no_k_fits_alone():
    # At 2048 tokens, batch 239 fits plain decoding but no k. Both codes give
    # each choice and the plan point does-not-fit, so no gain stop appears.
    cost = verified_cost([2048], 10**9, (185, 239))
    room, edge = cost["rows"][:2]
    assert [item["verdict"] for item in room["choices"]] == ["speculate"] * 2
    assert edge["baseline_fits"] is True
    assert [item["verdict"] for item in edge["choices"]] == ["does-not-fit"] * 2
    assert edge["plan_point"]["verdict"] == "does-not-fit"
    assert [item["first_batch_where_it_stops"] for item in cost["summary"]] == [
        None
    ] * 4


def test_the_verifier_catches_draws_from_another_stream(monkeypatch):
    # Another stream label still passes every bound of the build, but the
    # draws are not the documented ones, so the verifier names the first one.
    monkeypatch.setattr(spec_theory_simulation, "STREAM_LABEL", "another-stream")
    drifted = seal_report(build_report(CONFIG, REFERENCES))
    monkeypatch.undo()

    with pytest.raises(SpecTheoryVerificationError, match=r"simulation\.cells\[0\]"):
        verify_report(drifted)


def test_the_verifier_refuses_bad_inputs(sealed):
    with pytest.raises(SpecTheoryVerificationError, match="schema"):
        verify_report({"kind": "speculative_decoding_theory_model"})
    with pytest.raises(SpecTheoryVerificationError, match="schema"):
        verify_report([sealed])
    with pytest.raises(TypeError):
        verify_report(sealed, config=CONFIG.to_mapping())
    report = copy.deepcopy(sealed)
    report["kind"] = "prefix_cache_disaggregation_model"
    with pytest.raises(SpecTheoryVerificationError, match="kind"):
        verify_report(reseal(report))
    report = copy.deepcopy(sealed)
    report["schema_version"] = True
    with pytest.raises(SpecTheoryVerificationError, match="schema_version"):
        verify_report(reseal(report))
    assert dict(EVIDENCE_BOUNDARY) == sealed["evidence_boundary"]
