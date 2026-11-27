"""The Day 83 report from SYNTHETIC rank results, and from one real tiny run.

``synthetic_runner`` stands in for the launcher: it writes rank samples from
the ring formula with one alpha and one link bandwidth, plus a small offset
for each rank and iteration. Its reports are labeled synthetic. Only the
last test launches real gloo ranks, and it skips on a host without gloo.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from ai_journey.gloo_config import GlooAllreduceError, expected_sha256, parse_config
from ai_journey.gloo_launch import RESULT_SCHEMA, WorldRun, gloo_settings
from ai_journey.gloo_report import (
    MEASUREMENT_BOUNDARY,
    SYNTHETIC_BOUNDARY,
    build_report,
    measure_report,
)
from ai_journey.gloo_stats import size_statistics
from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import report_digest
from ai_journey.memory_access_report_io import MAX_REPORT_BYTES
from test_gloo_launch import requires_gloo

ROOT = Path(__file__).resolve().parents[1]
ALPHA_NS = 100_000
LINK_GB_PER_SECOND = 4


def small_mapping(world_sizes=(2, 4, 8), max_bytes=256 * 1024, iterations=4):
    data = json.loads((ROOT / "config/day-83-gloo-allreduce.json").read_text())
    data["launch"]["world_sizes"] = list(world_sizes)
    data["benchmark"].update(max_bytes=max_bytes, warmup=1, iterations=iterations)
    return data


def small_config(**changes):
    return parse_config(small_mapping(**changes))


def ring_ns(world_size, nbytes):
    return 2 * (world_size - 1) * ALPHA_NS + 2 * (world_size - 1) * nbytes // (
        world_size * LINK_GB_PER_SECOND
    )


def rank_result(plan, rank, **changes):
    sizes = []
    for nbytes in plan.sizes_bytes:
        base = ring_ns(plan.world_size, nbytes)
        sizes.append(
            {
                "bytes": nbytes,
                "elements": nbytes // 4,
                "samples_ns": [
                    base + 10 * ((rank + index) % 3) for index in range(plan.iterations)
                ],
                "checked_results": plan.warmup + plan.iterations,
                "mismatched_results": 0,
                "mismatched_elements": 0,
                "output_sha256": expected_sha256(
                    plan.world_size, nbytes // 4, plan.input_period
                ),
            }
        )
    record = {
        "schema": RESULT_SCHEMA,
        "rank": rank,
        "world_size": plan.world_size,
        "backend": "gloo",
        "timer": "time.perf_counter_ns",
        "torch_version": "2.15.0",
        "torch_threads": plan.threads_per_rank,
        "interface": "lo",
        "init_ns": 1000 + rank,
        "sizes": sizes,
    }
    record.update(changes)
    return record


def synthetic_runner(edit=None):
    """A runner that returns SYNTHETIC rank results; ``edit`` can break one."""

    def run(plan, *, timeout_seconds, grace_seconds):
        assert 0 < timeout_seconds <= 300 and grace_seconds == 5
        results = [rank_result(plan, rank) for rank in range(plan.world_size)]
        if edit is not None:
            edit(plan, results)
        # One tick of the 1 s clock of synthetic_report, so the worlds fit in
        # the run, as the verifier requires.
        return WorldRun(
            plan=plan,
            settings=gloo_settings("lo", plan.threads_per_rank),
            results=tuple(results),
            elapsed_ns=1_000_000_000,
            log_bytes=(0,) * plan.world_size,
        )

    return run


def steady_load():
    return (1.5, 1.25, 1.0)


def synthetic_report(config=None, edit=None, clock=None):
    ticks = iter(range(0, 10**12, 10**9))
    return measure_report(
        config or small_config(),
        runner=synthetic_runner(edit),
        clock=clock or (lambda: next(ticks)),
        load_average=steady_load,
    )


def test_a_synthetic_runner_makes_a_sealed_synthetic_report():
    report = synthetic_report()

    assert report["report_sha256"] == report_digest(report)
    assert report["measured"] is False
    assert report["runner"] == "injected"
    assert report["label"] == "synthetic timing, not a measurement"
    assert report["evidence_boundary"] == SYNTHETIC_BOUNDARY
    assert report["evidence_boundary"]["nccl_used"] is False
    assert [world["world_size"] for world in report["worlds"]] == [2, 4, 8]
    summary = report["summary"]
    assert summary["timed_samples"] == (2 + 4 + 8) * 5 * 4
    assert summary["checked_results"] == (2 + 4 + 8) * 5 * 5
    assert summary["load_average_before"] == [1.5, 1.25, 1.0]
    assert report["environment"]["torch_version"] == "2.15.0"


def test_the_report_keeps_the_raw_samples_and_derives_every_statistic():
    report = synthetic_report()
    world = report["worlds"][2]
    size = world["sizes"][-1]
    statistics = size_statistics(8, size["bytes"], size["rank_samples_ns"])

    assert size["bytes"] == 256 * 1024
    assert size["timing"] == statistics.summary.to_mapping()
    assert size["busbw_gb_per_second"] == statistics.busbw
    assert size["iteration_max_ns"] == list(statistics.maxima)
    assert size["gloo_ring_model"] == {"segments": 16, "segment_bytes": 16384}
    assert size["correctness"]["output_sha256"] == [expected_sha256(8, 65536, 251)] * 8
    assert world["gloo_settings"]["variables"]["GLOO_SOCKET_IFNAME"] == "lo"


def test_samples_from_one_ring_pair_agree_with_the_ring_formula():
    report = synthetic_report()

    for row in report["ring"]["worlds"]:
        # The offsets of 0 to 20 ns keep every error far below the tolerance.
        assert row["agrees"] is True
        assert row["max_abs_error"] < 1e-3
    fit = report["worlds"][0]["fit"]
    assert fit["ring_alpha_ns"] == pytest.approx(ALPHA_NS, rel=1e-3)
    assert fit["ring_link_gb_per_second"] == pytest.approx(4.0, rel=1e-3)


def break_rank(name, value, size_index=None):
    def edit(plan, results):
        if plan.world_size == 4:
            if size_index is None:
                results[1][name] = value
            else:
                results[1]["sizes"][size_index][name] = value

    return edit


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (break_rank("mismatched_results", 1, 2), "rank 1 had 1 results that differ"),
        (break_rank("output_sha256", "0" * 64, 0), "is not the exact sum"),
        (break_rank("samples_ns", [1, 2, 3], 0), "4 positive integers"),
        (break_rank("checked_results", 4, 0), "every warmup and timed result"),
        (break_rank("timer", "injected"), "timer must be time.perf_counter_ns"),
        (break_rank("torch_threads", 2), "other threads"),
        (break_rank("interface", "lo0"), "another interface"),
        (break_rank("torch_version", "2.14.0"), "one torch version"),
        (break_rank("rank", 0), "another rank or world"),
        (break_rank("sizes", []), "sizes differ from the plan"),
    ],
)
def test_a_broken_rank_result_stops_the_run_without_a_report(edit, message):
    with pytest.raises(GlooAllreduceError, match=message):
        synthetic_report(edit=edit)


def test_a_runner_that_runs_another_plan_is_refused():
    def other_plan(plan, *, timeout_seconds, grace_seconds):
        shorter = dataclasses.replace(plan, sizes_bytes=plan.sizes_bytes[:3])
        return synthetic_runner()(
            shorter, timeout_seconds=timeout_seconds, grace_seconds=grace_seconds
        )

    with pytest.raises(GlooAllreduceError, match="did not run the declared plan"):
        measure_report(small_config(), runner=other_plan, load_average=steady_load)


def test_a_run_past_its_budget_and_a_bad_load_reading_stop_the_run():
    late = iter([0, 0, 601 * 10**9])
    with pytest.raises(GlooAllreduceError, match="max_runtime_seconds=600"):
        synthetic_report(clock=lambda: next(late))
    with pytest.raises(GlooAllreduceError, match="three nonnegative floats"):
        build_report(
            small_config(), runner=synthetic_runner(), load_average=lambda: (1.0, 2.0)
        )


def widest_runner(plan, *, timeout_seconds, grace_seconds):
    """SYNTHETIC rank results whose numbers take the most JSON characters.

    Each time has 12 digits and each log size has 19: the widest numbers that
    a run within its budget of 900 s and ``os.stat`` can give.
    """

    run = synthetic_runner()(
        plan, timeout_seconds=timeout_seconds, grace_seconds=grace_seconds
    )
    results = []
    for record in run.results:
        sizes = [
            {
                **size,
                "samples_ns": [
                    900_000_000_000 + size["bytes"] + 7919 * index + 13 * record["rank"]
                    for index in range(plan.iterations)
                ],
            }
            for size in record["sizes"]
        ]
        results.append({**record, "init_ns": 999_999_999_999, "sizes": sizes})
    return WorldRun(
        plan=plan,
        settings=run.settings,
        results=tuple(results),
        elapsed_ns=999_999_999_999,
        log_bytes=((1 << 63) - 1,) * plan.world_size,
    )


def test_the_widest_report_of_the_largest_sweep_fits_the_config_bound():
    config = small_config(world_sizes=(2, 3, 4, 6, 8, 10, 12, 16), iterations=200)
    ticks = iter(range(0, 10**12, 10**9))

    report = measure_report(
        config,
        runner=widest_runner,
        clock=lambda: next(ticks),
        load_average=steady_load,
    )

    payload = canonical_json_bytes(report)
    assert report["summary"]["timed_samples"] == 61 * 5 * 200
    assert len(payload) <= config.report_bytes_bound() < MAX_REPORT_BYTES
    assert len(payload) > config.report_bytes_bound() // 2


@requires_gloo
def test_a_real_two_and_four_rank_run_is_a_measurement():
    config = small_config(world_sizes=(2, 4), max_bytes=16384, iterations=3)

    report = measure_report(config)

    assert report["measured"] is True and report["runner"] == "subprocess_gloo_world"
    assert report["evidence_boundary"] == MEASUREMENT_BOUNDARY
    assert report["summary"]["mismatched_results"] == 0
    for world in report["worlds"]:
        for size in world["sizes"]:
            assert size["correctness"]["mismatched_results"] == 0
            assert len(size["rank_samples_ns"]) == world["world_size"]
