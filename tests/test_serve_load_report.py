"""The report keeps the raw ticks and derives every table from them."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from ai_journey.memory_access_report import DIGEST_FIELD, report_digest
from ai_journey.memory_access_report_io import MAX_REPORT_BYTES
from ai_journey.serve_load_bench import BenchResult, Side, TimedPass, side_order
from ai_journey.serve_load_config import ServeLoadError, parse_config
from ai_journey.serve_load_mix import build_mix, closed_loop_schedule
from ai_journey.serve_load_report import (
    MARGIN_RULE,
    MEASUREMENT_LABEL,
    SYNTHETIC_LABEL,
    TICK_RULE,
    build_report,
    measure_report,
    outputs_sha256,
    report_bytes_bound,
)
from test_serve_load_config import pinned_mapping, small_config, small_mapping

LOAD = (1.0, 1.0, 1.0)
ROOT = Path(__file__).resolve().parents[1]


def parameter_count(spec):
    """The decoder parameter count, written out as transformer_lab counts it."""

    width, expansion = spec.embedding_dim, spec.feed_forward_expansion
    per_block = (4 + 2 * expansion) * width**2 + (9 + expansion) * width
    return (
        width * (2 * spec.vocab_size + spec.block_size)
        + spec.layer_count * per_block
        + 2 * width
    )


def synthetic_runner(config, *, devices, skipped, clock, load_average):
    """A stand-in for run_bench: fixed tick durations, no model, no torch."""

    requests = build_mix(config)
    sides = tuple(
        Side(device, size) for device in devices for size in config.load.batch_sizes
    )
    passes = []
    for repeat in range(config.load.repeats):
        for index in side_order(len(sides), repeat):
            side = sides[index]
            schedule = closed_loop_schedule(
                requests, side.batch_size, config.slot_tokens
            )
            ticks = tuple(
                1000
                + 50 * side.batch_size
                + 300 * len(tick.admitted)
                + 7 * ((tick.index + repeat) % 5)
                + (5000 if side.device == "mps" else 0)
                for tick in schedule.ticks
            )
            passes.append(TimedPass(index, repeat, ticks, LOAD, (1.25, 1.0, 1.0)))
    spec = config.model
    reference = tuple(
        tuple(
            (request.index + k) % spec.vocab_size for k in range(request.output_tokens)
        )
        for request in requests
    )
    warmup = config.load.warmup * len(sides)
    return BenchResult(
        devices=devices,
        skipped=skipped,
        sides=sides,
        passes=tuple(passes),
        warmup_passes=warmup,
        checked_passes=warmup + len(passes),
        mismatched_passes=0,
        reference_outputs=reference,
        reference_margin=0.125,
        model_sha256="ab" * 32,
        parameter_count=parameter_count(spec),
        kv_bytes=tuple(
            2
            * spec.layer_count
            * side.batch_size
            * config.slot_tokens
            * spec.embedding_dim
            * 4
            for side in sides
        ),
        timer="injected",
        torch_version="2.15.0",
        cpu_threads=config.load.cpu_threads,
        elapsed_ns=sum(sum(item.tick_ns) for item in passes) + 10**6,
        load_before=LOAD,
        load_after=(1.5, 1.0, 1.0),
    )


def synthetic_report(config=None, devices=("cpu",), skipped=()):
    return measure_report(
        config or small_config(),
        devices=devices,
        skipped=skipped,
        runner=synthetic_runner,
        load_average=lambda: LOAD,
    )


def two_device_config():
    return parse_config(small_mapping(devices=["cpu", "mps"]))


def test_a_synthetic_report_is_sealed_and_labeled_synthetic():
    report = synthetic_report()

    assert report[DIGEST_FIELD] == report_digest(report)
    assert report["measured"] is False
    assert report["label"] == SYNTHETIC_LABEL
    assert report["runner"] == "injected"
    assert report["measurement_scope"] == "synthetic_runner"
    assert report["evidence_boundary"]["synthetic_timing"] is True
    assert report["evidence_boundary"]["vllm_used"] is False
    assert report["summary"]["timed_passes"] == 9


def test_each_side_keeps_its_raw_passes_in_rotation_positions():
    report = synthetic_report(two_device_config(), devices=("cpu", "mps"))
    sides = report["sides"]

    assert [side["side"] for side in sides] == [
        "cpu-batch-1",
        "cpu-batch-2",
        "cpu-batch-4",
        "mps-batch-1",
        "mps-batch-2",
        "mps-batch-4",
    ]
    for index, side in enumerate(sides):
        assert [item["repeat"] for item in side["passes"]] == [0, 1, 2]
        for item in side["passes"]:
            assert side_order(6, item["repeat"])[item["position"]] == index
        assert side["ttft"]["count"] == 3 * 6
    assert len(report["costs"]["rows"]) == 2 * 6
    assert [row["batch_size"] for row in report["models"]["rows"]] == [1, 2, 4]


def test_the_report_keeps_the_reference_outputs_and_their_digest():
    report = synthetic_report()
    outputs = report["reference"]["outputs"]

    assert report["reference"]["outputs_sha256"] == outputs_sha256(
        tuple(tuple(item) for item in outputs)
    )
    assert [len(item) for item in outputs] == [
        request.output_tokens for request in build_mix(small_config())
    ]
    assert report["mix"]["output_tokens"] == sum(len(item) for item in outputs)


def test_a_skipped_device_is_named_in_the_report():
    report = synthetic_report(
        two_device_config(), devices=("cpu",), skipped=(("mps", "mps_unavailable"),)
    )

    assert report["devices"]["skipped"] == {"mps": "mps_unavailable"}
    assert report["summary"]["skipped"] == {"mps": "mps_unavailable"}
    assert {side["device"] for side in report["sides"]} == {"cpu"}


def test_a_real_cpu_run_is_a_measurement():
    report = measure_report(small_config(), load_average=lambda: LOAD)

    assert report["measured"] is True
    assert report["label"] == MEASUREMENT_LABEL
    assert report["runner"] == "serve_load_bench.run_bench"
    assert report["timer"] == "time.perf_counter_ns"
    assert report["evidence_boundary"]["local_engine_this_host"] is True
    assert report["model"]["parameter_count"] == parameter_count(small_config().model)


def broken(change):
    def runner(config, **keywords):
        return change(synthetic_runner(config, **keywords))

    return runner


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda result: replace(result, sides=result.sides[:2]), "declared sides"),
        (
            lambda result: replace(result, passes=result.passes[::-1]),
            "rotation",
        ),
        (lambda result: replace(result, mismatched_passes=1), "none may mismatch"),
        (
            lambda result: replace(result, checked_passes=result.checked_passes - 1),
            "every pass must be checked",
        ),
        (lambda result: replace(result, cpu_threads=4), "CPU threads"),
        (lambda result: replace(result, reference_margin=0.0), "reference lead"),
        (lambda result: replace(result, reference_margin=-0.5), "reference lead"),
        (lambda result: replace(result, elapsed_ns=61 * 10**9), "budget"),
        (
            lambda result: replace(
                result,
                reference_outputs=result.reference_outputs[:-1],
            ),
            "reference output",
        ),
        (lambda result: object(), "BenchResult"),
    ],
)
def test_the_report_refuses_a_result_that_breaks_the_plan(change, message):
    with pytest.raises(ServeLoadError, match=message):
        measure_report(small_config(), runner=broken(change), load_average=lambda: LOAD)


def test_the_pinned_report_fits_the_writer_and_a_huge_one_stops_before_running():
    data = pinned_mapping()
    data["requests"].update(count=256, max_output_tokens=60)
    data["load"].update(repeats=50)
    huge = parse_config(data)

    assert report_bytes_bound(parse_config(pinned_mapping())) < MAX_REPORT_BYTES

    def never(*arguments, **keywords):
        raise AssertionError("the runner must not start")

    with pytest.raises(ServeLoadError, match="larger than"):
        measure_report(huge, runner=never)


def test_build_report_needs_a_config():
    with pytest.raises(TypeError):
        build_report(None, None, runner_is_real=False)


def test_the_rules_name_the_clock_of_each_pass_and_the_lead_refusal():
    # run_schedule reads the clock before the first tick of each pass, so
    # with a counter clock the bench tests see one step for every tick.
    assert "at the start of each pass and after each tick" in TICK_RULE
    assert "stops before its first pass when the lead is not above zero" in (
        MARGIN_RULE
    )


def test_the_report_module_imports_without_torch_or_os_getloadavg():
    code = (
        "import os, sys; del os.getloadavg; sys.modules['torch'] = None; "
        "from ai_journey.serve_load_report import verification_scope; "
        "print(len(verification_scope()['cannot_recompute']))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "4"
