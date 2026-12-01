"""Run every declared world, check every rank, and seal one Day 83 report.

One run reads the load averages, then runs the worlds in increasing size:
for each world it reads the load averages, launches the ranks, waits for
them and reads the load averages again. A run budget on the run's clock
bounds the whole run, and each world gets the smaller of its declared
timeout and the budget that is left.

Every rank result must match the plan: the sizes, the counts, one timer,
one torch version, the threads and the interface that the launcher set.
A result that differs from the expected sum in any warmup or timed
iteration, or a last result whose digest is not the digest of the exact
sum, stops the run without a report. The statistics, the fit and the ring
comparison are derived from the raw samples, which the report keeps.

Only the subprocess launcher makes a measurement; any other runner makes a
report labeled synthetic. The SHA-256 seal follows ``memory_access_report``.
It detects drift and tampering. It is not a signature, and it cannot prove
that a timing was observed.
"""

from __future__ import annotations

import os
import platform
import re
import time
from collections.abc import Callable

import numpy

from .gloo_config import (
    BACKEND,
    INPUT_RULE,
    GlooAllreduceError,
    GlooConfig,
    expected_sha256,
    ring_segments,
)
from .gloo_fit import (
    CAN_SAY,
    CANNOT_SAY,
    FIT_METHOD,
    RESIDUAL_RULE,
    WorldFit,
    ring_comparison,
    world_fit,
)
from .gloo_launch import WorldPlan, WorldRun, launch_world, world_plan
from .gloo_stats import MAXIMUM_RULE, RATE_RULE, size_statistics
from .gloo_worker import TIMER
from .gpu_ceiling_report import read_load_average
from .gpu_ceiling_source import GpuCeilingError
from .memory_access_benchmark import PERCENTILE_METHOD
from .memory_access_report import DIGEST_FIELD, seal_report

REPORT_SCHEMA_VERSION = 1
REPORT_KIND = "gloo_allreduce_cpu"
REPORT_DIGEST_FIELD = DIGEST_FIELD
MEASUREMENT_SCOPE = "cpu_gloo_loopback_this_host"
SYNTHETIC_SCOPE = "synthetic_runner"
MEASUREMENT_LABEL = "host-specific CPU gloo loopback measurement"
SYNTHETIC_LABEL = "synthetic timing, not a measurement"
REAL_RUNNER = "subprocess_gloo_world"
INJECTED_RUNNER = "injected"
NS_PER_SECOND = 1_000_000_000
LOAD_SOURCE = (
    "os.getloadavg(): the 1, 5 and 15 minute load averages that uptime prints, "
    "read before and after each world and before and after the run"
)
TIMING_RULE = (
    "each iteration copies the rank input into the work tensor, runs "
    "dist.barrier(), then times dist.all_reduce alone with "
    "time.perf_counter_ns; the warmup iterations are not timed"
)
CHECK_RULE = (
    "after the clock stops, every warmup and timed result is compared with the "
    "exact expected sum by torch.equal; the SHA-256 of the last result of each "
    "size must equal the digest of the exact sum"
)
SEGMENT_RULE = (
    "gloo_ring_model: the segments and segment bytes that gloo allreduce.cc at "
    "the pinned commit picks for the size; a model of the source, not an "
    "observation of the run"
)
_TOKEN = re.compile(r"[A-Za-z0-9._+-]{1,64}")
_FALSE_CLAIMS = {
    "nccl_used": False,
    "gpu_used": False,
    "cuda_used": False,
    "nvlink_measured": False,
    "nvswitch_measured": False,
    "infiniband_measured": False,
    "multi_gpu_claim": False,
    "multi_node_claim": False,
    "production_claim": False,
    "vendor_result_claim": False,
    "portable_performance_claim": False,
}
MEASUREMENT_BOUNDARY = {
    "cpu_gloo_loopback_this_host": True,
    "host_specific": True,
    **_FALSE_CLAIMS,
    "statement": (
        "These are wall-clock times of torch.distributed all-reduces with the "
        "gloo backend between local processes on the CPU of the host that made "
        "this report, over its loopback interface, at the recorded load "
        "averages. All ranks share one CPU and one memory system. No NCCL, GPU, "
        "CUDA, NVLink, NVSwitch or InfiniBand was used, and no number here "
        "measures or predicts a GPU interconnect, a network of hosts or "
        "production training."
    ),
}
SYNTHETIC_BOUNDARY = {
    "cpu_gloo_loopback_this_host": False,
    "synthetic_timing": True,
    **_FALSE_CLAIMS,
    "statement": (
        "A stand-in runner made the rank results of this report, so each "
        "duration, rate, fit and ratio in it is synthetic. They are not "
        "measurements of this host or of any other host. No NCCL, GPU, CUDA, "
        "NVLink, NVSwitch or InfiniBand was used."
    ),
}
RECOMPUTED = (
    "the config through its parser, and its digest",
    "the sizes and elements of each world, and the gloo ring segments",
    "the digest of the exact expected sum of each size and world",
    "the maximum over the ranks of each iteration, the nearest-rank "
    "statistics and each rank median, from the raw samples",
    "each algbw and busbw and their ranges",
    "the fit of each world with its own closed form, each residual and each "
    "derived ring quantity",
    "the ring predictions, errors and agreement of each world",
    "the summary and the SHA-256 seal",
)
CANNOT_RECOMPUTE = (
    "the samples_ns of each rank: checked for form, then used for every "
    "statistic; the CPU that verifies cannot observe them again",
    "each output_sha256: compared with the digest of the exact sum, which the "
    "verifier rebuilds; a match cannot show that a rank computed it",
    "checked_results and the mismatch counts: checked to be complete and zero",
    "init_ns, the log byte counts, the gloo settings, the environment, the "
    "load averages and the elapsed times: checked for form and bounds only",
)
_RANK_FIELDS = {
    "schema",
    "rank",
    "world_size",
    "backend",
    "timer",
    "torch_version",
    "torch_threads",
    "interface",
    "init_ns",
    "sizes",
}
_SIZE_FIELDS = {
    "bytes",
    "elements",
    "samples_ns",
    "checked_results",
    "mismatched_results",
    "mismatched_elements",
    "output_sha256",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GlooAllreduceError(message)


def _token(value: object) -> str:
    if isinstance(value, str) and _TOKEN.fullmatch(value) is not None:
        return value
    return "unknown"


def host_environment(torch_version: str) -> dict[str, object]:
    """Describe the interpreter, libraries and CPU count, and name no host."""

    count = os.cpu_count()
    return {
        "python_version": _token(platform.python_version()),
        "python_implementation": _token(platform.python_implementation()),
        "numpy_version": _token(numpy.__version__),
        "torch_version": _token(torch_version),
        "platform_system": _token(platform.system()),
        "platform_machine": _token(platform.machine()),
        "cpu_count": count if type(count) is int and count > 0 else None,
    }


def verification_scope() -> dict[str, list[str]]:
    """State what the CPU verifier recomputes and what only the run saw."""

    return {"recomputed": list(RECOMPUTED), "cannot_recompute": list(CANNOT_RECOMPUTE)}


def _load(reader: Callable[[], tuple[float, float, float]]) -> list[float]:
    try:
        return read_load_average(reader)
    except GpuCeilingError as error:
        raise GlooAllreduceError(str(error)) from error


def _positive(value: object) -> bool:
    return type(value) is int and value > 0


def _check_rank(record: object, rank: int, plan: WorldPlan, interface: str) -> dict:
    _require(
        type(record) is dict and set(record) == _RANK_FIELDS,
        f"rank {rank}: the result fields do not match the schema",
    )
    _require(
        record["rank"] == rank and record["world_size"] == plan.world_size,
        f"rank {rank}: the result names another rank or world",
    )
    _require(record["backend"] == BACKEND, f"rank {rank}: the backend is not gloo")
    _require(record["timer"] == TIMER, f"rank {rank}: the timer must be {TIMER}")
    _require(
        record["torch_threads"] == plan.threads_per_rank
        and type(record["torch_threads"]) is int,
        f"rank {rank}: torch ran with other threads than the plan",
    )
    _require(
        record["interface"] == interface,
        f"rank {rank}: the rank saw another interface than the launcher set",
    )
    _require(_positive(record["init_ns"]), f"rank {rank}: init_ns must be positive")
    _require(
        _token(record["torch_version"]) == record["torch_version"],
        f"rank {rank}: the torch version must be a short token",
    )
    sizes = record["sizes"]
    _require(
        type(sizes) is list
        and [item.get("bytes") if type(item) is dict else None for item in sizes]
        == list(plan.sizes_bytes),
        f"rank {rank}: the sizes differ from the plan",
    )
    checked = plan.warmup + plan.iterations
    for item in sizes:
        label = f"rank {rank}, {item['bytes']} bytes"
        _require(set(item) == _SIZE_FIELDS, f"{label}: fields do not match the schema")
        _require(
            type(item["elements"]) is int and item["elements"] * 4 == item["bytes"],
            f"{label}: wrong element count",
        )
        samples = item["samples_ns"]
        _require(
            type(samples) is list
            and len(samples) == plan.iterations
            and all(_positive(value) for value in samples),
            f"{label}: samples_ns must hold {plan.iterations} positive integers",
        )
        _require(
            item["checked_results"] == checked and type(item["checked_results"]) is int,
            f"{label}: every warmup and timed result must be checked",
        )
        for name in ("mismatched_results", "mismatched_elements"):
            _require(
                type(item[name]) is int and item[name] >= 0,
                f"{label}: {name} must be a nonnegative integer",
            )
        _require(
            type(item["output_sha256"]) is str
            and _SHA256.fullmatch(item["output_sha256"]) is not None,
            f"{label}: output_sha256 must be a SHA-256 digest",
        )
    return record


def _size_record(
    run: WorldRun, index: int, config: GlooConfig, records: list[dict]
) -> dict[str, object]:
    plan = run.plan
    nbytes = plan.sizes_bytes[index]
    entries = [record["sizes"][index] for record in records]
    for rank, entry in enumerate(entries):
        _require(
            entry["mismatched_results"] == 0 and entry["mismatched_elements"] == 0,
            f"world {plan.world_size}, {nbytes} bytes: rank {rank} had "
            f"{entry['mismatched_results']} results that differ from the exact sum",
        )
    expected = expected_sha256(plan.world_size, nbytes // 4, plan.input_period)
    for rank, entry in enumerate(entries):
        _require(
            entry["output_sha256"] == expected,
            f"world {plan.world_size}, {nbytes} bytes: the last result of rank "
            f"{rank} is not the exact sum",
        )
    samples = [entry["samples_ns"] for entry in entries]
    statistics = size_statistics(plan.world_size, nbytes, samples)
    return {
        "bytes": nbytes,
        "elements": nbytes // 4,
        "gloo_ring_model": ring_segments(
            nbytes, plan.world_size, config.max_segment_bytes
        ),
        "rank_samples_ns": samples,
        **statistics.to_mapping(),
        "correctness": {
            "expected_sha256": expected,
            "output_sha256": [entry["output_sha256"] for entry in entries],
            "checked_results": sum(entry["checked_results"] for entry in entries),
            "mismatched_results": 0,
            "mismatched_elements": 0,
        },
    }


def _world_record(
    config: GlooConfig, run: WorldRun, load: dict[str, list[float]]
) -> tuple[dict[str, object], WorldFit, str]:
    """Check one world and return its record, its fit and its torch version."""

    plan = run.plan
    _require(
        type(run.settings) is dict and type(run.settings.get("interface")) is str,
        "a world must name the interface that its ranks used",
    )
    interface = run.settings["interface"]
    _require(
        type(run.results) is tuple and len(run.results) == plan.world_size,
        f"world {plan.world_size}: one result for each rank",
    )
    records = [
        _check_rank(record, rank, plan, interface)
        for rank, record in enumerate(run.results)
    ]
    versions = {record["torch_version"] for record in records}
    _require(len(versions) == 1, "every rank must run one torch version")
    _require(
        _positive(run.elapsed_ns)
        and type(run.log_bytes) is tuple
        and len(run.log_bytes) == plan.world_size
        and all(type(value) is int and value >= 0 for value in run.log_bytes),
        f"world {plan.world_size}: the elapsed time and log sizes are malformed",
    )
    sizes = [
        _size_record(run, index, config, records)
        for index in range(len(plan.sizes_bytes))
    ]
    fit = world_fit(
        plan.world_size,
        plan.sizes_bytes,
        [size["timing"]["median_ns"] for size in sizes],
    )
    record = {
        "world_size": plan.world_size,
        "gloo_settings": dict(run.settings),
        "host_load": load,
        "elapsed_ns": run.elapsed_ns,
        "ranks": [
            {
                "rank": record["rank"],
                "torch_threads": record["torch_threads"],
                "init_ns": record["init_ns"],
                "log_bytes": run.log_bytes[record["rank"]],
            }
            for record in records
        ],
        "sizes": sizes,
        "fit": fit.to_mapping(),
    }
    return record, fit, versions.pop()


def summarize(
    label: str, worlds: list[dict], ring: dict, load: dict
) -> dict[str, object]:
    """Reduce a run to the numbers that a reader checks first."""

    rows = []
    for world, agreement in zip(worlds, ring["worlds"]):
        sizes = world["sizes"]
        peak = max(sizes, key=lambda size: size["busbw_gb_per_second"])
        rows.append(
            {
                "world_size": world["world_size"],
                "smallest_median_ns": sizes[0]["timing"]["median_ns"],
                "largest_median_ns": sizes[-1]["timing"]["median_ns"],
                "largest_busbw_gb_per_second": sizes[-1]["busbw_gb_per_second"],
                "peak_busbw_gb_per_second": peak["busbw_gb_per_second"],
                "peak_busbw_bytes": peak["bytes"],
                "intercept_ns": world["fit"]["intercept_ns"],
                "slope_ns_per_byte": world["fit"]["slope_ns_per_byte"],
                "max_relative_residual": world["fit"]["max_relative_residual"],
                "ring_alpha_ns": world["fit"]["ring_alpha_ns"],
                "ring_link_gb_per_second": world["fit"]["ring_link_gb_per_second"],
                "ring_max_abs_error": agreement["max_abs_error"],
                "ring_agrees": agreement["agrees"],
                "load_average_before": world["host_load"]["before"],
                "load_average_after": world["host_load"]["after"],
            }
        )
    return {
        "label": label,
        "world_sizes": [world["world_size"] for world in worlds],
        "sizes": len(worlds[0]["sizes"]),
        "timed_samples": sum(
            len(samples)
            for world in worlds
            for size in world["sizes"]
            for samples in size["rank_samples_ns"]
        ),
        "checked_results": sum(
            size["correctness"]["checked_results"]
            for world in worlds
            for size in world["sizes"]
        ),
        "mismatched_results": 0,
        "worlds": rows,
        "load_average_before": load["before"],
        "load_average_after": load["after"],
    }


def build_report(
    config: GlooConfig,
    *,
    runner: Callable[..., WorldRun] | None = None,
    clock: Callable[[], int] = time.perf_counter_ns,
    load_average: Callable[[], tuple[float, float, float]] = os.getloadavg,
) -> dict[str, object]:
    """Run every world and assemble the unsealed report.

    ``runner=None`` launches real gloo worlds through ``launch_world``. Any
    other runner makes the report synthetic.
    """

    if not isinstance(config, GlooConfig):
        raise TypeError("config must be a GlooConfig")
    measured = runner is None
    run_world = launch_world if runner is None else runner
    limit = config.benchmark.max_runtime_seconds * NS_PER_SECOND
    before = _load(load_average)
    started = clock()
    worlds, fits, versions = [], {}, set()
    for world_size in config.launch.world_sizes:
        left = limit - (clock() - started)
        _require(
            left > 0,
            f"the run passed max_runtime_seconds={config.benchmark.max_runtime_seconds}",
        )
        world_before = _load(load_average)
        plan = world_plan(config, world_size)
        run = run_world(
            plan,
            timeout_seconds=min(config.launch.world_timeout_seconds, left / 1e9),
            grace_seconds=config.launch.shutdown_grace_seconds,
        )
        _require(
            isinstance(run, WorldRun) and run.plan == plan,
            f"world {world_size}: the runner did not run the declared plan",
        )
        world_load = {"before": world_before, "after": _load(load_average)}
        record, fits[world_size], version = _world_record(config, run, world_load)
        worlds.append(record)
        versions.add(version)
    elapsed = clock() - started
    _require(
        0 < elapsed <= limit,
        f"the run passed max_runtime_seconds={config.benchmark.max_runtime_seconds}",
    )
    load = {"source": LOAD_SOURCE, "before": before, "after": _load(load_average)}
    _require(len(versions) == 1, "every world must run one torch version")
    ring = ring_comparison(
        fits, config.ring_check.reference_world_size, config.ring_check.tolerance
    )
    label = MEASUREMENT_LABEL if measured else SYNTHETIC_LABEL
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "measured": measured,
        "measurement_scope": MEASUREMENT_SCOPE if measured else SYNTHETIC_SCOPE,
        "label": label,
        "evidence_boundary": dict(
            MEASUREMENT_BOUNDARY if measured else SYNTHETIC_BOUNDARY
        ),
        "backend": BACKEND,
        "runner": REAL_RUNNER if measured else INJECTED_RUNNER,
        "timer": TIMER,
        "percentile_method": PERCENTILE_METHOD,
        "config": config.to_mapping(),
        "config_sha256": config.fingerprint(),
        "environment": host_environment(versions.pop()),
        "method": {
            "timing": TIMING_RULE,
            "maximum": MAXIMUM_RULE,
            "rates": RATE_RULE,
            "input": INPUT_RULE,
            "check": CHECK_RULE,
            "segments": SEGMENT_RULE,
        },
        "host_load": load,
        "worlds": worlds,
        "fit": {
            "method": FIT_METHOD,
            "residual_rule": RESIDUAL_RULE,
            "can_say": list(CAN_SAY),
            "cannot_say": list(CANNOT_SAY),
        },
        "ring": ring,
        "verification": verification_scope(),
        "run": {"max_runtime_ns": limit, "elapsed_ns": elapsed},
        "summary": summarize(label, worlds, ring, load),
    }


def measure_report(
    config: GlooConfig,
    *,
    runner: Callable[..., WorldRun] | None = None,
    clock: Callable[[], int] = time.perf_counter_ns,
    load_average: Callable[[], tuple[float, float, float]] = os.getloadavg,
) -> dict[str, object]:
    """Run the lab and return the report sealed with its SHA-256 digest."""

    return seal_report(
        build_report(config, runner=runner, clock=clock, load_average=load_average)
    )
