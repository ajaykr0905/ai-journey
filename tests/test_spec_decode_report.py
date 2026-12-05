"""The Day 88 report keeps the raw run and derives every figure from it.

``fake_result`` builds a bench result without torch: reference tokens of
the declared lengths, the n-gram traces that those tokens give, draft-model
traces that accept one draft in every other step, and fixed times. Other
test modules use it to tamper with a synthetic report.
"""

from dataclasses import replace
from fractions import Fraction

import pytest

from ai_journey.inference_speculative import SpeculativePlan
from ai_journey.memory_access_report import DIGEST_FIELD, report_digest
from ai_journey.memory_access_report_io import MAX_REPORT_BYTES
from ai_journey.serve_load_bench import side_order
from ai_journey.spec_decode_bench import BenchResult, TimedPass, sides_of
from ai_journey.spec_decode_config import (
    SpecDecodeError,
    parameter_count,
    parse_config,
)
from ai_journey.spec_decode_mix import build_mix
from ai_journey.spec_decode_ngram import propose_ngram
from ai_journey.spec_decode_report import (
    MEASUREMENT_BOUNDARY,
    SYNTHETIC_LABEL,
    build_report,
    measure_report,
    report_bytes_bound,
    require_report_size,
)
from test_spec_decode_config import pinned_mapping, small_config, small_mapping

LOAD = (1.5, 1.25, 1.0)


def reference_tokens(config):
    """Outputs that repeat a short cycle, so prompt lookup can hit."""

    vocab = config.target.vocab_size
    return tuple(
        tuple((request.index + position % 3) % vocab for position in range(n))
        for request, n in (
            (request, request.output_tokens) for request in build_mix(config)
        )
    )


def ngram_trace(config, request, output, k):
    drafted, accepted = [], []
    emitted = 1
    while emitted < request.output_tokens:
        width = min(k, request.output_tokens - emitted - 1)
        context = [*request.prompt, *output[:emitted]]
        drafts = propose_ngram(
            context,
            min_n=config.ngram.prompt_lookup_min,
            max_n=config.ngram.prompt_lookup_max,
            k=width,
            max_model_len=config.slot_tokens,
        )
        count = 0
        while count < len(drafts) and drafts[count] == output[emitted + count]:
            count += 1
        drafted.append(len(drafts))
        accepted.append(count)
        emitted += count + 1
    return tuple(drafted), tuple(accepted)


def draft_trace(request, k):
    drafted, accepted = [], []
    emitted = 1
    while emitted < request.output_tokens:
        width = min(k, request.output_tokens - emitted - 1)
        count = min(width, 1 - len(drafted) % 2)
        drafted.append(width)
        accepted.append(count)
        emitted += count + 1
    return tuple(drafted), tuple(accepted)


def trace_of(config, side, reference):
    requests = build_mix(config)
    if side.drafter == "none":
        return tuple(((0,) * (request.output_tokens - 1),) * 2 for request in requests)
    if side.drafter == "ngram":
        return tuple(
            ngram_trace(config, request, output, side.draft_tokens)
            for request, output in zip(requests, reference)
        )
    return tuple(draft_trace(request, side.draft_tokens) for request in requests)


def fake_result(config, devices=("cpu",), skipped=()):
    """A synthetic bench result whose every fact follows the bench rules."""

    reference = reference_tokens(config)
    sides = sides_of(config, devices)
    traces = tuple(trace_of(config, side, reference) for side in sides)
    requests = build_mix(config)
    passes = []
    for repeat in range(config.load.repeats):
        for index in side_order(len(sides), repeat):
            side = sides[index]
            times = []
            for request, (drafted, _) in zip(requests, traces[index]):
                steps = len(drafted)
                draft = 0 if side.drafter == "none" else 40 * steps + 7 * sum(drafted)
                verify = 300 * steps + 25 * sum(drafted) + repeat
                times.append((1000 + 10 * request.index + index, draft, verify))
            passes.append(TimedPass(index, repeat, tuple(times), LOAD, LOAD))
    timed = sum(sum(map(sum, item.times)) for item in passes)
    return BenchResult(
        devices=devices,
        skipped=skipped,
        sides=sides,
        passes=tuple(passes),
        traces=traces,
        warmup_passes=config.load.warmup * len(sides),
        checked_passes=(config.load.warmup + config.load.repeats) * len(sides),
        mismatched_passes=0,
        reference_outputs=reference,
        reference_margin=0.5,
        target_sha256="a" * 64,
        draft_sha256="b" * 64,
        target_parameters=parameter_count(config.target),
        draft_parameters=parameter_count(config.draft),
        timer="injected",
        torch_version="not-measured",
        cpu_threads=config.load.cpu_threads,
        elapsed_ns=timed + 10**6,
        load_before=LOAD,
        load_after=LOAD,
    )


def fake_runner(config, *, devices=("cpu",), skipped=(), **_):
    return fake_result(config, devices, skipped)


def synthetic_report(config=None):
    return measure_report(config or small_config(), runner=fake_runner)


def test_an_injected_runner_makes_a_sealed_synthetic_report():
    report = synthetic_report()

    assert report[DIGEST_FIELD] == report_digest(report)
    assert report["measured"] is False
    assert report["label"] == SYNTHETIC_LABEL
    assert report["runner"] == "injected"
    assert report["evidence_boundary"]["synthetic_timing"] is True
    assert report["evidence_boundary"]["vllm_used"] is False
    assert [side["side"] for side in report["sides"]] == [
        "cpu-plain",
        "cpu-draft-model-k2",
        "cpu-draft-model-k4",
        "cpu-ngram-k2",
        "cpu-ngram-k4",
    ]
    assert [row["side"] for row in report["speedups"]] == [
        side["side"] for side in report["sides"][1:]
    ]
    assert [row["side"] for row in report["model"]["rows"]] == [
        "cpu-draft-model-k2",
        "cpu-draft-model-k4",
    ]


def test_each_side_keeps_its_trace_its_passes_and_its_statistics():
    config = small_config()
    report = synthetic_report(config)
    requests = build_mix(config)

    for index, side in enumerate(report["sides"]):
        assert len(side["trace"]) == len(requests)
        assert [item["repeat"] for item in side["passes"]] == list(range(3))
        assert [item["position"] for item in side["passes"]] == [
            side_order(5, repeat).index(index) for repeat in range(3)
        ]
        assert side["ttft"]["count"] == 3 * len(requests)
        assert side["timed_passes"] == 3
    plain = report["sides"][0]["acceptance"]["all"]
    assert plain["acceptance_rate"] is None and plain["tokens_per_step"] == 1.0


def test_a_model_row_uses_speculative_plan_with_the_measured_inputs():
    report = synthetic_report()
    row = report["model"]["rows"][0]
    side = report["sides"][1]
    plain = report["sides"][0]
    parts = report["speedups"][0]
    figures = side["acceptance"]["all"]
    plan = SpeculativePlan(2, figures["accepted_tokens"], figures["drafted_tokens"])
    chosen = side["passes"][parts["median_repeat"]]["times"]
    base = plain["passes"][parts["plain_median_repeat"]]["times"]
    plain_ns = sum(draft + verify for _, draft, verify in base)
    plain_steps = plain["acceptance"]["all"]["steps"]
    cost = Fraction(
        sum(draft for _, draft, _ in chosen) * plain_steps,
        figures["drafted_tokens"] * plain_ns,
    )
    step_cost = Fraction(
        sum(draft + verify for _, draft, verify in chosen) * plain_steps,
        figures["steps"] * plain_ns,
    )

    assert row["acceptance_rate"] == figures["acceptance_rate"] > 0
    assert row["iid_tokens_per_step"] == float(
        plan.expected_output_tokens_per_target_pass
    )
    assert row["draft_cost_per_token"] == float(cost)
    assert row["textbook_speedup"] == float(
        plan.expected_output_tokens_per_target_pass / (1 + 2 * cost)
    )
    assert row["measured_step_cost"] == float(step_cost) == parts["step_cost"]
    assert row["measured_speedup"] == parts["speedup"]
    reach = [
        SpeculativePlan(2, i, 1000).expected_output_tokens_per_target_pass >= step_cost
        for i in range(1, 1001)
    ]
    first = reach.index(True) + 1 if True in reach else None
    assert row["break_even_acceptance"] == (None if first is None else first / 1000)


def test_the_summary_lists_every_side_with_its_speedup():
    report = synthetic_report()
    rows = report["summary"]["rows"]

    assert [row["side"] for row in rows] == [side["side"] for side in report["sides"]]
    assert rows[0]["speedup"] is None
    assert rows[1]["speedup"] == report["speedups"][0]["speedup"]
    assert report["summary"]["timed_passes"] == 15


def test_the_pinned_report_fits_the_writer_and_a_huge_mix_does_not():
    data = pinned_mapping()
    assert report_bytes_bound(parse_config(data)) < MAX_REPORT_BYTES
    data["requests"].update(
        count=64, min_output_tokens=200, max_output_tokens=400, max_prompt_tokens=100
    )
    data["target"]["block_size"] = data["draft"]["block_size"] = 512
    data["load"].update(repeats=25, draft_tokens=[1, 2, 4, 8])

    with pytest.raises(SpecDecodeError, match="could be larger"):
        require_report_size(parse_config(data))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: replace(r, mismatched_passes=1), "none may mismatch"),
        (lambda r: replace(r, checked_passes=1), "none may mismatch"),
        (lambda r: replace(r, passes=r.passes[::-1]), "rotation"),
        (lambda r: replace(r, sides=r.sides[:-1]), "declared sides"),
        (lambda r: replace(r, traces=r.traces[:-1]), "one trace"),
        (lambda r: replace(r, cpu_threads=2), "CPU threads"),
        (lambda r: replace(r, reference_margin=0.0), "above zero"),
        (lambda r: replace(r, reference_margin=1), "above zero"),
        (lambda r: replace(r, target_parameters=1), "other sizes"),
        (lambda r: replace(r, elapsed_ns=61 * 10**9), "budget"),
        (
            lambda r: replace(r, reference_outputs=r.reference_outputs[:-1]),
            "declared length",
        ),
    ],
)
def test_a_result_that_breaks_a_bench_rule_makes_no_report(change, message):
    config = small_config()

    with pytest.raises(SpecDecodeError, match=message):
        build_report(config, change(fake_result(config)), runner_is_real=False)


def test_a_real_cpu_run_is_labeled_a_measurement():
    import torch

    config = parse_config(small_mapping(repeats=3, warmup=0))

    report = measure_report(config, load_average=lambda: LOAD)

    assert report["measured"] is True
    assert report["measurement_scope"] == "local_engine_this_host"
    assert report["evidence_boundary"] == MEASUREMENT_BOUNDARY
    assert report["environment"]["torch_version"] == str(torch.__version__)
    assert report["checks"]["mismatched_passes"] == 0


def test_the_lookup_sources_split_each_ngram_side_by_kind_and_source():
    report = synthetic_report()
    sides = {side["draft_tokens"]: side for side in report["sides"][3:]}

    assert [row["draft_tokens"] for row in report["lookup_sources"]] == [2, 4]
    for row in report["lookup_sources"]:
        figures = sides[row["draft_tokens"]]["acceptance"]
        for kind in ("repetitive", "distinct"):
            cells = row[kind].values()
            assert (
                sum(cell["verify_steps"] for cell in cells)
                == (figures[kind]["verify_steps"])
            )
            assert (
                sum(cell["drafted_tokens"] for cell in cells)
                == (figures[kind]["drafted_tokens"])
            )
            assert (
                sum(cell["accepted_tokens"] for cell in cells)
                == (figures[kind]["accepted_tokens"])
            )
