"""The independent verifier accepts sealed reports and rejects every tamper.

Each tamper edits one field and then seals the report again, so the digest
matches and only the rebuild can catch the edit. The last tests show the
limit of the verifier: it cannot observe a time again.
"""

import copy

import pytest

from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from ai_journey.spec_decode_config import parse_config
from ai_journey.spec_decode_report import CANNOT_RECOMPUTE, measure_report
from ai_journey.spec_decode_verify import SpecDecodeVerificationError, verify_report
from test_spec_decode_config import small_config, small_mapping
from test_spec_decode_report import LOAD, fake_result, synthetic_report


def unsealed(report):
    return {key: value for key, value in report.items() if key != DIGEST_FIELD}


def reseal(report, change):
    edited = copy.deepcopy(unsealed(report))
    change(edited)
    return seal_report(edited)


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_report()


@pytest.fixture(scope="module")
def measured():
    config = parse_config(small_mapping(repeats=3, warmup=1))
    return config, measure_report(config, load_average=lambda: LOAD)


def test_a_synthetic_report_verifies_and_says_so(synthetic):
    summary = verify_report(synthetic, config=small_config())

    assert summary["measured"] is False
    assert summary["scope"] == "synthetic_runner"
    assert summary["report_sha256"] == synthetic[DIGEST_FIELD]
    assert summary["mismatched_passes"] == 0


def test_a_real_cpu_report_verifies_with_its_ngram_traces_rebuilt(measured):
    config, report = measured

    summary = verify_report(report, config=config)

    assert summary["measured"] is True
    assert summary["scope"] == "local_engine_this_host"
    assert summary["devices"] == ["cpu"]
    assert summary["checked_passes"] == 5 * 4
    ngram = [side for side in report["sides"] if side["drafter"] == "ngram"]
    assert all(side["acceptance"]["repetitive"]["drafted_tokens"] for side in ngram)


def first_ngram(report):
    return next(
        index
        for index, side in enumerate(report["sides"])
        if side["drafter"] == "ngram"
    )


def edit_time(report):
    report["sides"][1]["passes"][0]["times"][0][2] += 1


def edit_ngram_trace(report):
    side = report["sides"][first_ngram(report)]
    side["trace"][0]["accepted"][0] += 1


def edit_draft_trace(report):
    report["sides"][1]["trace"][0]["drafted"][0] -= 1


def edit_type(report):
    report["sides"][1]["draft_tokens"] = 2.0


def edit_bool(report):
    report["checks"]["mismatched_passes"] = False


def edit_plain_draft(report):
    report["sides"][0]["passes"][0]["times"][0][1] = 5


def edit_speedup(report):
    report["speedups"][0]["speedup"] *= 1.01


def edit_model_row(report):
    report["model"]["rows"][0]["break_even_acceptance"] = 0.5


def edit_summary(report):
    report["summary"]["rows"][0]["ttft_median_ns"] += 1


def edit_claim(report):
    report["evidence_boundary"]["vllm_used"] = True


def edit_measured(report):
    report["measured"] = True


def edit_outputs(report):
    report["reference"]["outputs"][0][0] ^= 1


def edit_lead(report):
    report["reference"]["min_lead"] = 0.0


def edit_elapsed(report):
    report["run"]["elapsed_ns"] = 1


def edit_skip(report):
    report["devices"]["skipped"] = {"mps": "no_reason"}


def edit_environment(report):
    report["environment"]["platform_system"] = "/Users/someone"


def edit_extra(report):
    report["note"] = "extra"


def edit_rotation(report):
    report["sides"][2]["passes"][1]["position"] += 1


def edit_load(report):
    report["sides"][0]["passes"][0]["load_before"] = [1, 1, 1]


def edit_mix(report):
    report["mix"]["kinds"]["repetitive"] += 1


def edit_parameters(report):
    report["models"]["draft"]["parameter_count"] += 1


def edit_method(report):
    report["method"]["ngram"] = "a different proposer"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (edit_time, "side cpu-draft-model-k2"),
        (edit_ngram_trace, "the trace of cpu-ngram-k2"),
        (edit_draft_trace, "the trace of cpu-draft-model-k2"),
        (edit_type, "draft-model-k2"),
        (edit_bool, "checks"),
        (edit_plain_draft, "a draft time only with a drafter"),
        (edit_speedup, "speedups"),
        (edit_model_row, "model rows"),
        (edit_summary, "summary"),
        (edit_claim, "evidence_boundary"),
        (edit_measured, "host timer"),
        (edit_outputs, "digest"),
        (edit_lead, "min_lead"),
        (edit_elapsed, "fit inside"),
        (edit_skip, "known reason"),
        (edit_environment, "short token"),
        (edit_extra, "schema"),
        (edit_rotation, "rotation"),
        (edit_load, "nonnegative floats"),
        (edit_mix, "mix"),
        (edit_parameters, "draft model"),
        (edit_method, "method"),
    ],
)
def test_a_resealed_tamper_fails_verification(synthetic, change, message):
    with pytest.raises(SpecDecodeVerificationError, match=message):
        verify_report(reseal(synthetic, change))


def test_an_edit_without_a_new_seal_fails_on_the_digest(synthetic):
    edited = copy.deepcopy(synthetic)
    edited["sides"][0]["ttft"]["median_ns"] += 1

    with pytest.raises(SpecDecodeVerificationError, match="digest"):
        verify_report(edited)


def test_a_report_of_another_config_fails_the_binding(synthetic):
    other = parse_config({**small_mapping(), "name": "another-config"})

    with pytest.raises(SpecDecodeVerificationError, match="another config"):
        verify_report(synthetic, config=other)


def test_a_measured_report_tampered_in_its_draft_acceptance_fails(measured):
    config, report = measured

    def change(edited):
        side = edited["sides"][1]
        side["trace"][0]["accepted"][0] = side["trace"][0]["drafted"][0] + 1

    with pytest.raises(SpecDecodeVerificationError, match="0 to d drafts"):
        verify_report(reseal(report, change), config=config)


def test_the_report_names_what_the_verifier_cannot_recompute(synthetic):
    scope = synthetic["verification"]

    assert scope["cannot_recompute"] == list(CANNOT_RECOMPUTE)
    assert any("raw times" in item for item in scope["cannot_recompute"])
    assert any("draft model" in item for item in scope["cannot_recompute"])


def test_a_consistent_report_of_other_times_still_verifies():
    """The seal shows consistency only: it cannot prove that a time was seen."""

    config = small_config()

    def slower(config, **_):
        result = fake_result(config)
        passes = tuple(
            type(item)(
                item.side,
                item.repeat,
                tuple((t * 2, d * 2, v * 2) for t, d, v in item.times),
                item.load_before,
                item.load_after,
            )
            for item in result.passes
        )
        timed = sum(sum(map(sum, item.times)) for item in passes)
        return type(result)(
            **{**result.__dict__, "passes": passes, "elapsed_ns": timed + 1}
        )

    report = measure_report(config, runner=slower)

    assert verify_report(report, config=config)["measured"] is False


def test_a_resealed_lookup_source_edit_fails(synthetic):
    def change(report):
        cell = report["lookup_sources"][0]["repetitive"]["output"]
        cell["accepted_tokens"] += 1

    with pytest.raises(SpecDecodeVerificationError, match="lookup_sources"):
        verify_report(reseal(synthetic, change))
