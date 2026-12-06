"""Run the Day 89 lab and seal one report of every side.

A run picks the devices, runs ``radix_serve_bench.run_bench`` and keeps its
raw tick durations and its memory readings. The report rebuilds the
workloads from the declared config and the reference outputs, replays the
plan of each side, and derives every count, statistic, fit and explanation
from those inputs, so the independent verifier can derive them again.

Only ``run_bench`` with the host timer makes a measurement. Any other
runner or clock makes a report labeled synthetic. A measurement must also
read the load averages of this host, so ``measure_report`` refuses a
stand-in load reader for it. The SHA-256 seal follows
``memory_access_report``. It detects drift and tampering. It is not a
signature, and it cannot prove that a timing was observed.

Torch loads only inside ``run_bench``, and the load averages are read only
when a run starts, so this module and the verifier import on a host without
torch or ``os.getloadavg``.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable

from .memory_access_benchmark import TIMER, timer_name
from .memory_access_plan import canonical_json_bytes
from .memory_access_report import DIGEST_FIELD, seal_report
from .memory_access_report_io import MAX_REPORT_BYTES
from .radix_serve_bench import (
    CHECK_RULE,
    LOAD_RULE,
    MEMORY_RULE,
    NS_PER_SECOND,
    ROTATION_RULE,
    BenchResult,
    MemoryReading,
    all_plans,
    all_sides,
    run_bench,
    side_order,
)
from .radix_serve_config import MODES, RadixServeConfig, RadixServeError, request_count
from .radix_serve_schedule import ORDER_RULE, TICK_RULE, PassPlan
from .radix_serve_stats import (
    EXPLAIN_RULE,
    FIT_RULE,
    explain,
    fit_line,
    fit_mapping,
    mean,
    ttft_points,
)
from .radix_serve_tree import TREE_RULE
from .radix_serve_workload import (
    CHAT_RULE,
    CONTROL_RULE,
    BuiltWorkload,
    build_workload,
    outputs_sha256,
    replay,
    workload_sha256,
)
from .serve_load_stats import METRIC_RULE, RATE_RULE, STATISTICS_RULE, side_statistics

REPORT_SCHEMA_VERSION = 1
REPORT_KIND = "radix_serve_lab"
REPORT_DIGEST_FIELD = DIGEST_FIELD
MEASUREMENT_SCOPE = "local_engine_this_host"
SYNTHETIC_SCOPE = "synthetic_runner"
MEASUREMENT_LABEL = "host-specific in-process prefix KV reuse measurement"
SYNTHETIC_LABEL = "synthetic timing, not a measurement"
REAL_RUNNER = "radix_serve_bench.run_bench"
INJECTED_RUNNER = "injected"
# The method texts of the engine, which imports torch, live here, so the
# verifier can compare them on a host without torch.
ENGINE_RULE = (
    "radix_serve_engine.RadixSlotEngine: the Day 87 SlotEngine with all slots "
    "in one tensor (layers, 2, B, heads, slot_tokens, head_dim); a hit copies "
    "the KV of each tree edge into the slot; prefill_from runs the suffix from "
    "the hit on, writes its KV into the slot, and attends to every key of the "
    "slot up to each position; the decode step and the argmax are those of Day 87"
)
PASS_RULE = (
    "a tick runs the scheduler, the decode step, the copies of each hit, the "
    "prefill and the tree inserts, then copies the new tokens to host memory "
    "with Tensor.tolist(), which waits for the device; the clock reads "
    "time.perf_counter_ns() at the start of each pass and after each tick; "
    "each pass starts with an empty tree, runs with gc.disable() as timeit "
    "does, and frees its tree when it ends"
)
REFERENCE_RULE = (
    "serve_load_engine.reference_outputs: transformer_cache.generate_cached("
    "model, prompt, new_tokens=n, top_k=1, seed=0) on the CPU, one request at "
    "a time, with no prefix reuse; every warmup and timed pass must return "
    "each output equal to it token for token"
)
MARGIN_RULE = (
    "serve_load_engine.reference_margin of each workload: the smallest lead of "
    "a reference token over the largest other logit, from one full forward "
    "pass of the CPU model; the run stops before its first pass when a lead "
    "is not above zero"
)
MEMORY_BOUNDARY = (
    "tree_peak_bytes and tree_final_bytes are the storage bytes of the tree "
    "tensors after the busiest and the last tick of the memory pass, and they "
    "must equal the cached tokens times kv_bytes_per_token. "
    "full_recompute_bytes is the KV that a pass without reuse computes for "
    "its prompts. On MPS, the allocator readings include every live tensor, "
    "with the model, the slots and its own rounding. These numbers cannot "
    "show a shared paged pool: here a hit is a copy, so a running request "
    "holds its prefix twice, once in the tree and once in its slot. They "
    "cannot show allocator fragmentation, prefill activations, process RSS "
    "or any GPU server."
)
_FALSE_CLAIMS = {
    "sglang_used": False,
    "vllm_used": False,
    "cuda_used": False,
    "nvidia_gpu_used": False,
    "cloud_instance_used": False,
    "http_server_used": False,
    "tokenizer_used": False,
    "trained_model": False,
    "production_claim": False,
    "portable_performance_claim": False,
}
MEASUREMENT_BOUNDARY = {
    "local_engine_this_host": True,
    "host_specific": True,
    **_FALSE_CLAIMS,
    "statement": (
        "These are wall-clock times of the batched decode loop of this "
        "repository with and without prefix KV reuse, in one Python process on "
        "the host that made this report, at the recorded load averages. The "
        "model is a seeded, untrained decoder, so its tokens are not text. No "
        "SGLang, vLLM, HTTP server, tokenizer, CUDA, NVIDIA GPU or cloud "
        "instance ran. The radix tree, the scheduler and the engine are code "
        "of this repository, not the code of either project."
    ),
}
SYNTHETIC_BOUNDARY = {
    "local_engine_this_host": False,
    "synthetic_timing": True,
    **_FALSE_CLAIMS,
    "statement": (
        "A stand-in runner or clock made the tick durations of this report, "
        "so each latency, throughput and fit in it is synthetic. They are not "
        "measurements of this host or of any other host. No SGLang, vLLM, "
        "CUDA, NVIDIA GPU or cloud instance ran."
    ),
}
RECOMPUTED = (
    "the config through its parser, and its digest",
    "the prompts of each workload from the SHA-256 draw rules, with the chat "
    "history from the reference outputs, and each workload digest",
    "the schedule of each workload, mode and batch size, with a token trie and "
    "a scheduler of the verifier's own: each admission, hit, insert, eviction "
    "and tree count",
    "the parameter count and the KV bytes per token, with closed forms of the "
    "verifier's own",
    "the rotation order of the timed passes and every pass count",
    "each TTFT, TPOT and end-to-end latency, each nearest-rank statistic, each "
    "throughput and its range and the tick-kind statistics, from the raw tick "
    "durations",
    "each least-squares fit and each TTFT explanation, with exact fractions",
    "each KV byte count from the token counts, and the check that each tree "
    "byte reading equals its cached tokens times the KV bytes per token",
    "the digest and the lengths of the reference outputs",
    "the summary and the SHA-256 seal",
)
CANNOT_RECOMPUTE = (
    "the tick_ns of each pass: checked for form, then used for every "
    "statistic and fit; the CPU that verifies cannot observe them again",
    "the reference outputs: checked for count, length and vocabulary, then "
    "used for the chat prompts and the tree keys; the verifier has no model "
    "to generate them",
    "the model digest, the reference leads and the token check of each pass: "
    "each lead must be above zero, the counts complete and the mismatches zero",
    "the MPS allocator readings: checked for form only",
    "the environment, the load averages and the elapsed times: checked for "
    "form and bounds only",
)
# Upper bounds of the canonical JSON bytes of the parts of one report.
_PASS_BYTES = 256
_SIDE_BYTES = 4096
_TOKEN_BYTES = 5
_REPORT_BYTES = 65536


def verification_scope() -> dict[str, list[str]]:
    """State what the CPU verifier recomputes and what only the run saw."""

    return {"recomputed": list(RECOMPUTED), "cannot_recompute": list(CANNOT_RECOMPUTE)}


def method() -> dict[str, str]:
    """Every rule text of the lab, as the report keeps it."""

    return {
        "control": CONTROL_RULE,
        "chat": CHAT_RULE,
        "tree": TREE_RULE,
        "order": ORDER_RULE,
        "tick": TICK_RULE,
        "engine": ENGINE_RULE,
        "pass": PASS_RULE,
        "reference": REFERENCE_RULE,
        "margin": MARGIN_RULE,
        "rotation": ROTATION_RULE,
        "check": CHECK_RULE,
        "memory": MEMORY_RULE,
        "metrics": METRIC_RULE,
        "statistics": STATISTICS_RULE,
        "rates": RATE_RULE,
        "fit": FIT_RULE,
        "explain": EXPLAIN_RULE,
        "load": LOAD_RULE,
    }


def pass_ticks_bound(workload: object, batch_size: int) -> int:
    """The most ticks that one pass of a workload can take at batch size ``B``.

    Each tick returns at least one token, so a pass has at most ``W`` ticks
    for ``W`` output tokens. The loop also never leaves a slot free while a
    request is ready. So a tick either fills all ``B`` slots, or it runs one
    request of every chain that has work left: a chat is one chain of turns,
    and any other request is a chain of its own. Graham's bound for list
    scheduling follows: at most ``W / B`` full ticks, and at most ``L``
    other ticks, for the longest chain of ``L`` output tokens.
    """

    high = workload.output_tokens.high
    total = high * request_count(workload)
    chain = high * getattr(workload, "turns", 1)
    return min(total, -(-total // batch_size) + chain)


def report_bytes_bound(config: RadixServeConfig) -> int:
    """An upper bound of the canonical JSON bytes of a report of this config.

    The tick durations set the size. ``N`` ticks of the timed passes sum to
    less than the budget ``T``, so by the inequality of the means their
    decimal digits sum to less than ``N * (log10(T / N) + 1)``, which is
    below ``N * (len(str(T // N)) + 1)``. One comma follows each duration.
    """

    plan = config.load
    total = _REPORT_BYTES + 4 * len(canonical_json_bytes(config.to_mapping()))
    ticks = sides = 0
    for workload in config.workloads.workloads:
        total += workload.output_tokens.high * request_count(workload) * _TOKEN_BYTES
        for size in plan.batch_sizes:
            ticks += pass_ticks_bound(workload, size)
            sides += 1
    sides *= len(plan.devices) * len(MODES)
    ticks *= len(plan.devices) * len(MODES) * plan.repeats
    budget = plan.max_runtime_seconds * NS_PER_SECOND
    total += sides * (_SIDE_BYTES + plan.repeats * _PASS_BYTES)
    return total + ticks * (len(str(max(1, budget // ticks))) + 2)


def require_report_size(config: RadixServeConfig) -> None:
    """Refuse a config whose report could pass the bound of the writer."""

    if report_bytes_bound(config) >= MAX_REPORT_BYTES:
        raise RadixServeError(
            f"the report of this config could be larger than {MAX_REPORT_BYTES} "
            "bytes: declare fewer requests, batch sizes or repeats"
        )


def rebuild_workloads(
    config: RadixServeConfig, outputs: tuple[tuple[tuple[int, ...], ...], ...]
) -> tuple[BuiltWorkload, ...]:
    """The workloads of a run, with the chat prompts from its reference outputs."""

    spec = config.workloads
    if len(outputs) != len(spec.workloads):
        raise RadixServeError("one reference output list for each workload")
    return tuple(
        build_workload(item, spec.seed, config.model.vocab_size, replay(answers))
        for item, answers in zip(spec.workloads, outputs)
    )


def _device_memory(reading: MemoryReading) -> dict[str, int] | None:
    values = reading.device_bytes
    if values is None:
        return None
    return {"start": values[0], "peak": max(values), "end": values[-1]}


def _side_records(
    config: RadixServeConfig,
    result: BenchResult,
    workloads: tuple[BuiltWorkload, ...],
    plans: dict[tuple[str, str, int], PassPlan],
) -> list[dict[str, object]]:
    by_name = {workload.name: workload for workload in workloads}
    per_token = result.kv_bytes_per_token
    count = len(result.sides)
    records = []
    for index, side in enumerate(result.sides):
        plan = plans[(side.workload, side.mode, side.batch_size)]
        workload = by_name[side.workload]
        passes = [item for item in result.passes if item.side == index]
        visits = []
        for item in passes:
            visits.append(
                {
                    "repeat": item.repeat,
                    "position": side_order(count, item.repeat).index(index),
                    "tick_ns": list(item.tick_ns),
                    "load_before": list(item.load_before),
                    "load_after": list(item.load_after),
                }
            )
        tick_lists = [item.tick_ns for item in passes]
        statistics = side_statistics(
            workload.load_requests(), plan.schedule, tick_lists
        )
        points = ttft_points(plan, tick_lists)
        counts = plan.to_mapping()
        reading = result.memory[index]
        records.append(
            {
                "side": side.name,
                "device": side.device,
                "workload": side.workload,
                "mode": side.mode,
                "slot_kv_bytes": result.slot_kv_bytes[index],
                "plan": counts,
                "hit_rate": counts["hit_tokens"] / counts["prompt_tokens"],
                **statistics,
                "ttft_mean_ns": float(mean([y for _, y in points])),
                "admission_prefill_tokens_mean": float(mean([x for x, _ in points])),
                "kv": {
                    "full_recompute_bytes": counts["prompt_tokens"] * per_token,
                    "computed_bytes": counts["computed_prefill_tokens"] * per_token,
                    "reused_bytes": counts["hit_tokens"] * per_token,
                    "tree_peak_bytes": max(reading.tree_bytes),
                    "tree_final_bytes": reading.tree_bytes[-1],
                    "device_allocated_bytes": _device_memory(reading),
                },
                "passes": visits,
            }
        )
    return records


def _fits_and_explanations(
    config: RadixServeConfig,
    result: BenchResult,
    plans: dict[tuple[str, str, int], PassPlan],
) -> tuple[list[dict], list[dict]]:
    index = {side: number for number, side in enumerate(result.sides)}
    passes: dict[int, list[tuple[int, ...]]] = {}
    for item in result.passes:
        passes.setdefault(item.side, []).append(item.tick_ns)
    names = [workload.name for workload in config.workloads.workloads]
    fits, explanations = [], []
    for device in result.devices:
        for size in config.load.batch_sizes:
            means, points = {}, []
            for name in names:
                for mode in MODES:
                    side = next(
                        item
                        for item in result.sides
                        if (item.device, item.workload, item.mode, item.batch_size)
                        == (device, name, mode, size)
                    )
                    found = ttft_points(plans[(name, mode, size)], passes[index[side]])
                    means[(name, mode)] = (
                        mean([x for x, _ in found]),
                        mean([y for _, y in found]),
                    )
                    if mode == "no-reuse":
                        points.extend(found)
            fit = fit_line(points)
            fits.append({"device": device, "batch_size": size, **fit_mapping(fit)})
            for name in names:
                for mode in MODES[1:]:
                    explanations.append(
                        {
                            "device": device,
                            "workload": name,
                            "batch_size": size,
                            "mode": mode,
                            **explain(
                                fit, means[(name, "no-reuse")], means[(name, mode)]
                            ),
                        }
                    )
    return fits, explanations


def _check_result(config: RadixServeConfig, result: BenchResult) -> None:
    plan = config.load
    if not isinstance(result, BenchResult):
        raise RadixServeError("the runner must return a BenchResult")
    if result.sides != all_sides(config, result.devices):
        raise RadixServeError("the runner did not run the declared sides")
    order = [
        (index, repeat)
        for repeat in range(plan.repeats)
        for index in side_order(len(result.sides), repeat)
    ]
    if [(item.side, item.repeat) for item in result.passes] != order:
        raise RadixServeError("the timed passes do not follow the rotation")
    requests = {
        workload.name: request_count(workload)
        for workload in config.workloads.workloads
    }
    expected = sum(
        requests[side.workload] * (plan.warmup + plan.repeats) for side in result.sides
    )
    if (
        result.mismatched_sequences != 0
        or result.checked_passes != result.warmup_passes + len(result.passes)
        or result.warmup_passes != plan.warmup * len(result.sides)
        or result.checked_sequences != expected
    ):
        raise RadixServeError("every pass must be checked, and none may mismatch")
    if result.cpu_threads != plan.cpu_threads:
        raise RadixServeError("the run used other CPU threads than the config")
    if len(result.memory) != len(result.sides) or len(result.slot_kv_bytes) != len(
        result.sides
    ):
        raise RadixServeError("one memory reading and one slot size for each side")
    leads = result.reference_margins
    if len(leads) != len(config.workloads.workloads) or not all(
        type(lead) is float and math.isfinite(lead) and lead > 0 for lead in leads
    ):
        raise RadixServeError("each reference lead must be a float above zero")


def summarize(
    label: str, measured: bool, sides: list[dict], result: BenchResult
) -> dict[str, object]:
    """Reduce a run to the numbers that a reader checks first."""

    rows = []
    for side in sides:
        passes = side["passes"]
        rows.append(
            {
                "side": side["side"],
                "device": side["device"],
                "workload": side["workload"],
                "mode": side["mode"],
                "batch_size": side["batch_size"],
                "hit_rate": side["hit_rate"],
                "hit_tokens": side["plan"]["hit_tokens"],
                "ttft_median_ns": side["ttft"]["median_ns"],
                "ttft_p90_ns": side["ttft"]["p90_ns"],
                "ttft_iqr_ns": side["ttft"]["iqr_ns"],
                "tpot_median_ns": side["tpot"]["median_ns"],
                "tpot_p90_ns": side["tpot"]["p90_ns"],
                "output_tokens_per_second": side["output_tokens_per_second"],
                "tree_peak_bytes": side["kv"]["tree_peak_bytes"],
                "load_average_first_pass": passes[0]["load_before"],
                "load_average_last_pass": passes[-1]["load_after"],
            }
        )
    return {
        "label": label,
        "measured": measured,
        "devices": list(result.devices),
        "skipped": {device: reason for device, reason in result.skipped},
        "timed_passes": len(result.passes),
        "checked_passes": result.checked_passes,
        "checked_sequences": result.checked_sequences,
        "mismatched_sequences": result.mismatched_sequences,
        "rows": rows,
        "load_average_before": list(result.load_before),
        "load_average_after": list(result.load_after),
    }


def build_report(
    config: RadixServeConfig, result: BenchResult, *, runner_is_real: bool
) -> dict[str, object]:
    """Assemble the unsealed report of one bench result."""

    # gloo_report reads os.getloadavg when it loads, so it loads here and not
    # at the top: the verifier imports this module on a host without it.
    from .gloo_report import host_environment

    if not isinstance(config, RadixServeConfig):
        raise TypeError("config must be a RadixServeConfig")
    _check_result(config, result)
    measured = runner_is_real and result.timer == TIMER
    label = MEASUREMENT_LABEL if measured else SYNTHETIC_LABEL
    workloads = rebuild_workloads(config, result.reference_outputs)
    plans = all_plans(config, workloads)
    sides = _side_records(config, result, workloads, plans)
    fits, explanations = _fits_and_explanations(config, result, plans)
    limit = config.load.max_runtime_seconds * NS_PER_SECOND
    timed = sum(sum(item.tick_ns) for item in result.passes)
    if type(result.elapsed_ns) is not int or not timed < result.elapsed_ns <= limit:
        raise RadixServeError(
            "the timed passes must fit inside a run that ends within its budget"
        )
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "measured": measured,
        "measurement_scope": MEASUREMENT_SCOPE if measured else SYNTHETIC_SCOPE,
        "label": label,
        "evidence_boundary": dict(
            MEASUREMENT_BOUNDARY if measured else SYNTHETIC_BOUNDARY
        ),
        "runner": REAL_RUNNER if runner_is_real else INJECTED_RUNNER,
        "timer": result.timer,
        "percentile_method": STATISTICS_RULE,
        "config": config.to_mapping(),
        "config_sha256": config.fingerprint(),
        "environment": host_environment(result.torch_version),
        "method": method(),
        "workloads": [
            {
                "workload": workload.name,
                "requests": len(workload.requests),
                "prompt_tokens": workload.prompt_tokens,
                "output_tokens": workload.output_tokens,
                "workload_sha256": workload_sha256(workload),
                "outputs": [list(item) for item in workload.outputs],
                "outputs_sha256": outputs_sha256(workload.outputs),
                "min_lead": lead,
            }
            for workload, lead in zip(workloads, result.reference_margins)
        ],
        "model": {
            "parameter_count": result.parameter_count,
            "model_sha256": result.model_sha256,
            "dtype": "float32",
            "kv_bytes_per_token": result.kv_bytes_per_token,
        },
        "devices": {
            "run": list(result.devices),
            "skipped": {device: reason for device, reason in result.skipped},
            "cpu_threads": result.cpu_threads,
        },
        "host_load": {
            "source": LOAD_RULE,
            "before": list(result.load_before),
            "after": list(result.load_after),
        },
        "checks": {
            "warmup_passes": result.warmup_passes,
            "timed_passes": len(result.passes),
            "checked_passes": result.checked_passes,
            "checked_sequences": result.checked_sequences,
            "mismatched_sequences": result.mismatched_sequences,
        },
        "sides": sides,
        "fits": fits,
        "explanations": explanations,
        "memory_boundary": MEMORY_BOUNDARY,
        "run": {"max_runtime_ns": limit, "elapsed_ns": result.elapsed_ns},
        "verification": verification_scope(),
        "summary": summarize(label, measured, sides, result),
    }


def measure_report(
    config: RadixServeConfig,
    *,
    devices: tuple[str, ...] = ("cpu",),
    skipped: tuple[tuple[str, str], ...] = (),
    runner: Callable[..., BenchResult] | None = None,
    clock: Callable[[], int] = time.perf_counter_ns,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
) -> dict[str, object]:
    """Run the lab and return the report sealed with its SHA-256 digest.

    ``runner=None`` runs the real bench. Any other runner makes the report
    synthetic, and so does a clock that is not the host timer.
    ``load_average=None`` lets the bench read ``os.getloadavg``. A
    measurement keeps the load averages of this host. So with the real
    runner and the host timer, a load reader other than ``os.getloadavg``
    raises ``RadixServeError`` before the run starts.
    """

    require_report_size(config)
    host_reader = getattr(os, "getloadavg", None)
    stand_in_load = load_average is not None and load_average is not host_reader
    if runner is None and timer_name(clock) == TIMER and stand_in_load:
        raise RadixServeError(
            "a measurement must read os.getloadavg: use a stand-in load reader "
            "only with a stand-in runner or clock"
        )
    run = run_bench if runner is None else runner
    result = run(
        config,
        devices=devices,
        skipped=skipped,
        clock=clock,
        load_average=load_average,
    )
    report = build_report(config, result, runner_is_real=runner is None)
    return seal_report(report)
