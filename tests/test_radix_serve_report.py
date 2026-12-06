"""The report derives every count, fit and explanation from the run, then seals."""

import dataclasses

import pytest
import torch

from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import DIGEST_FIELD, report_digest
from ai_journey.memory_access_report_io import MAX_REPORT_BYTES
from ai_journey.radix_serve_bench import (
    BenchResult,
    MemoryReading,
    TimedPass,
    all_plans,
    all_sides,
)
from ai_journey.radix_serve_config import MODES, RadixServeError, parse_config
from ai_journey.radix_serve_report import (
    MEASUREMENT_BOUNDARY,
    SYNTHETIC_BOUNDARY,
    build_report,
    measure_report,
    pass_ticks_bound,
    report_bytes_bound,
    require_report_size,
)
from ai_journey.radix_serve_workload import build_workloads
from ai_journey.serve_load_bench import side_order
from ai_journey.serve_load_engine import build_model
from test_radix_serve_config import pinned_mapping, small_config
from test_radix_serve_workload import answer

LOAD = (1.5, 1.25, 1.0)
BASE_NS = 100_000
TOKEN_NS = 1_000


def synthetic_result(config, devices=("cpu",)):
    """A stand-in run: each tick takes BASE_NS + TOKEN_NS per prefill token.

    The outputs come from the stand-in model of the workload tests, so the
    report and the verifier must accept any outputs of the declared form.
    """

    workloads = build_workloads(config, answer)
    plans = all_plans(config, workloads)
    sides = all_sides(config, devices)
    per_token = 2 * config.model.layer_count * config.model.embedding_dim * 4
    passes = []
    for repeat in range(config.load.repeats):
        for index in side_order(len(sides), repeat):
            side = sides[index]
            plan = plans[(side.workload, side.mode, side.batch_size)]
            ticks = tuple(
                BASE_NS + TOKEN_NS * tokens + repeat
                for tokens in plan.tick_prefill_tokens
            )
            passes.append(TimedPass(index, repeat, ticks, LOAD, LOAD))
    memory = []
    for side in sides:
        plan = plans[(side.workload, side.mode, side.batch_size)]
        tree = tuple(tokens * per_token for tokens in plan.tick_cached_tokens)
        device = None
        if side.device == "mps":
            device = (5_000_000, *(5_000_000 + value for value in tree))
        memory.append(MemoryReading(tree, device))
    timed = sum(sum(item.tick_ns) for item in passes)
    requests = {workload.name: len(workload.requests) for workload in workloads}
    runs = config.load.warmup + config.load.repeats
    return BenchResult(
        devices=devices,
        skipped=(),
        sides=sides,
        passes=tuple(passes),
        memory=tuple(memory),
        warmup_passes=config.load.warmup * len(sides),
        checked_passes=runs * len(sides),
        checked_sequences=sum(requests[side.workload] * runs for side in sides),
        mismatched_sequences=0,
        reference_outputs=tuple(workload.outputs for workload in workloads),
        reference_margins=tuple(0.25 for _ in workloads),
        model_sha256="0" * 64,
        parameter_count=build_model(config.model).parameter_count,
        kv_bytes_per_token=per_token,
        slot_kv_bytes=tuple(
            side.batch_size * config.slot_tokens * per_token for side in sides
        ),
        timer="injected",
        # A CPU wheel on Linux adds a local label such as "+cpu" to the
        # version, so take the version from the torch that runs the test.
        torch_version=str(torch.__version__),
        cpu_threads=config.load.cpu_threads,
        elapsed_ns=timed + 10**6,
        load_before=LOAD,
        load_after=LOAD,
    )


def synthetic_runner(devices=("cpu",)):
    def runner(config, **_):
        return synthetic_result(config, devices)

    return runner


@pytest.fixture(scope="module")
def synthetic():
    return measure_report(small_config(), runner=synthetic_runner())


def test_a_stand_in_runner_makes_a_synthetic_sealed_report(synthetic):
    report = synthetic

    assert report["measured"] is False
    assert report["measurement_scope"] == "synthetic_runner"
    assert report["label"] == "synthetic timing, not a measurement"
    assert report["runner"] == "injected" and report["timer"] == "injected"
    assert report["evidence_boundary"] == SYNTHETIC_BOUNDARY
    assert report[DIGEST_FIELD] == report_digest(report)
    assert len(report["sides"]) == 24
    assert report["checks"]["mismatched_sequences"] == 0
    assert report["environment"]["torch_version"] == str(torch.__version__)


def test_each_side_keeps_the_counts_of_its_plan(synthetic):
    config = small_config()
    plans = all_plans(config, build_workloads(config, answer))

    for side in synthetic["sides"]:
        plan = plans[(side["workload"], side["mode"], side["batch_size"])]
        counts = plan.to_mapping()
        assert side["plan"] == counts
        assert side["hit_rate"] == counts["hit_tokens"] / counts["prompt_tokens"]
        assert side["kv"]["tree_peak_bytes"] == counts["peak_cached_tokens"] * 512
        assert side["kv"]["reused_bytes"] == counts["hit_tokens"] * 512
        assert side["kv"]["device_allocated_bytes"] is None
        assert side["ttft"]["count"] == 4 * 3
        assert [item["repeat"] for item in side["passes"]] == [0, 1, 2]


def test_a_linear_tick_cost_gives_its_slope_and_no_residual(synthetic):
    fits = synthetic["fits"]

    assert [(fit["device"], fit["batch_size"]) for fit in fits] == [
        ("cpu", 1),
        ("cpu", 2),
    ]
    for fit in fits:
        assert fit["slope_ns_per_token"] == TOKEN_NS
        assert fit["intercept_ns"] == BASE_NS + 1
        assert fit["points"] == 4 * 4 * 3
    explanations = synthetic["explanations"]
    assert len(explanations) == 2 * 4 * 2
    assert {item["mode"] for item in explanations} == set(MODES[1:])
    for item in explanations:
        assert item["residual_ns"] == 0.0
        assert item["predicted_change_ns"] == item["measured_change_ns"]
        assert (
            item["measured_change_ns"] == -TOKEN_NS * item["saved_prefill_tokens_mean"]
        )


def test_the_summary_has_one_row_for_each_side(synthetic):
    rows = synthetic["summary"]["rows"]

    assert [row["side"] for row in rows] == [
        side["side"] for side in synthetic["sides"]
    ]
    assert rows[0]["load_average_first_pass"] == list(LOAD)
    assert synthetic["summary"]["checked_sequences"] == 24 * 4 * 4


def test_an_mps_side_keeps_its_allocator_readings():
    config = small_config(devices=["cpu", "mps"])
    report = measure_report(
        config, devices=("cpu", "mps"), runner=synthetic_runner(("cpu", "mps"))
    )

    for side in report["sides"]:
        memory = side["kv"]["device_allocated_bytes"]
        if side["device"] == "cpu":
            assert memory is None
        else:
            peak = side["kv"]["tree_peak_bytes"]
            assert memory == {
                "start": 5_000_000,
                "peak": 5_000_000 + peak,
                "end": 5_000_000 + side["kv"]["tree_final_bytes"],
            }


def test_a_real_cpu_run_is_a_measurement_within_its_size_bound():
    config = small_config()
    report = measure_report(config)

    assert report["measured"] is True
    assert report["evidence_boundary"] == MEASUREMENT_BOUNDARY
    assert report["runner"] == "radix_serve_bench.run_bench"
    assert report["model"]["kv_bytes_per_token"] == 512
    assert all(item["min_lead"] > 0 for item in report["workloads"])
    assert len(canonical_json_bytes(report)) < report_bytes_bound(config)
    assert report_bytes_bound(config) < MAX_REPORT_BYTES


def test_a_measurement_refuses_a_stand_in_load_reader():
    config = small_config()

    with pytest.raises(RadixServeError, match="must read os.getloadavg"):
        measure_report(config, load_average=lambda: LOAD)
    report = measure_report(
        config, runner=synthetic_runner(), load_average=lambda: LOAD
    )
    assert report["measured"] is False
    assert report["host_load"]["before"] == list(LOAD)


@pytest.mark.parametrize(
    "change",
    [
        lambda result: dataclasses.replace(result, sides=result.sides[::-1]),
        lambda result: dataclasses.replace(result, passes=result.passes[::-1]),
        lambda result: dataclasses.replace(result, mismatched_sequences=1),
        lambda result: dataclasses.replace(
            result, checked_sequences=result.checked_sequences - 1
        ),
        lambda result: dataclasses.replace(result, cpu_threads=2),
        lambda result: dataclasses.replace(
            result, reference_margins=(0.0, 0.25, 0.25, 0.25)
        ),
        lambda result: dataclasses.replace(result, memory=result.memory[1:]),
        lambda result: dataclasses.replace(result, elapsed_ns=1),
        lambda result: dataclasses.replace(result, elapsed_ns=61 * 10**9),
    ],
)
def test_the_report_refuses_a_run_that_breaks_its_contract(change):
    config = small_config()

    with pytest.raises(RadixServeError):
        build_report(config, change(synthetic_result(config)), runner_is_real=False)


def test_the_pinned_config_fits_the_writer_and_a_larger_one_does_not():
    pinned = parse_config(pinned_mapping())
    larger = pinned_mapping()
    larger["load"]["repeats"] = 20

    require_report_size(pinned)
    assert report_bytes_bound(pinned) < MAX_REPORT_BYTES
    with pytest.raises(RadixServeError, match="could be larger"):
        require_report_size(parse_config(larger))


@pytest.mark.parametrize("capacity", [200, 512, 4096])
def test_no_plan_takes_more_ticks_than_its_bound(capacity):
    data = pinned_mapping()
    data["cache"]["capacity_tokens"] = capacity
    data["load"]["batch_sizes"] = [1, 3, 8]
    config = parse_config(data)
    workloads = build_workloads(config, lambda request: (1,) * request.output_tokens)
    plans = all_plans(config, workloads)

    for spec in config.workloads.workloads:
        for size in config.load.batch_sizes:
            for mode in MODES:
                ticks = len(plans[(spec.name, mode, size)].schedule.ticks)
                assert ticks <= pass_ticks_bound(spec, size)
