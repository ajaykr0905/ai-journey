"""Run the Day 87 load test and seal one report of every side.

A run picks the devices, runs ``serve_load_bench.run_bench`` and keeps
its raw tick durations. Every statistic, cost row and model row of the
report is derived from those durations, the declared config and the
schedule, so the independent verifier can derive them again. The report
keeps the reference outputs too, so a reader can hash them and check
their lengths against the mix.

Only ``run_bench`` with the host timer makes a measurement. Any other
runner or clock makes a report labeled synthetic. The SHA-256 seal follows
``memory_access_report``. It detects drift and tampering. It is not a
signature, and it cannot prove that a timing was observed.

Torch loads only inside ``run_bench``, and the load averages are read
only when a run starts, so this module and the verifier import on a host
without torch or ``os.getloadavg``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from hashlib import sha256

from .memory_access_benchmark import TIMER
from .memory_access_plan import canonical_json_bytes
from .memory_access_report import DIGEST_FIELD, seal_report
from .memory_access_report_io import MAX_REPORT_BYTES
from .serve_load_bench import (
    CHECK_RULE,
    LOAD_RULE,
    NS_PER_SECOND,
    ROTATION_RULE,
    BenchResult,
    run_bench,
    side_order,
)
from .serve_load_config import ServeLoadConfig, ServeLoadError
from .serve_load_cost import COST_BOUNDARY, COST_RULE, cost_rows
from .serve_load_mix import (
    DRAW_RULE,
    SCHEDULE_RULE,
    SLOT_RULE,
    build_mix,
    closed_loop_schedule,
    mix_sha256,
)
from .serve_load_model import MODEL_BOUNDARY, MODEL_RULE, batch_models
from .serve_load_stats import (
    METRIC_RULE,
    RATE_RULE,
    STATISTICS_RULE,
    side_statistics,
)

REPORT_SCHEMA_VERSION = 1
REPORT_KIND = "serve_load_test"
REPORT_DIGEST_FIELD = DIGEST_FIELD
MEASUREMENT_SCOPE = "local_engine_this_host"
SYNTHETIC_SCOPE = "synthetic_runner"
MEASUREMENT_LABEL = "host-specific in-process serving load-test measurement"
SYNTHETIC_LABEL = "synthetic timing, not a measurement"
REAL_RUNNER = "serve_load_bench.run_bench"
INJECTED_RUNNER = "injected"
# The method texts of the engine, which imports torch, live here, so the
# verifier can compare them on a host without torch.
ENGINE_RULE = (
    "serve_load_engine.SlotEngine: B slots of slot_tokens keys and values in "
    "each layer; a decode step runs all B slots with one token each and masks "
    "every key after the slot position; a prefill runs the admitted prompts "
    "right-padded under the causal mask; the next token is the argmax"
)
TICK_RULE = (
    "a tick runs the decode step for its running requests, then the prefill "
    "for its admitted ones, then copies the new tokens to host memory with "
    "Tensor.tolist(), which waits for the device; the clock reads "
    "time.perf_counter_ns() at the start of each pass and after each tick"
)
REFERENCE_RULE = (
    "transformer_cache.generate_cached(model, prompt, new_tokens=n, top_k=1, "
    "seed=0) on the CPU, one request at a time; every warmup and timed run "
    "must return each output equal to it token for token"
)
MARGIN_RULE = (
    "the smallest lead of a reference token over the largest other logit, "
    "from one full forward pass of the CPU model over each prompt and output; "
    "the run stops before its first pass when the lead is not above zero; "
    "a run returns another token only after a numeric change larger than the "
    "lead"
)
_FALSE_CLAIMS = {
    "vllm_used": False,
    "cuda_used": False,
    "nvidia_gpu_used": False,
    "cloud_instance_used": False,
    "http_server_used": False,
    "tokenizer_used": False,
    "trained_model": False,
    "instance_cost_claim": False,
    "production_claim": False,
    "portable_performance_claim": False,
}
MEASUREMENT_BOUNDARY = {
    "local_engine_this_host": True,
    "host_specific": True,
    **_FALSE_CLAIMS,
    "statement": (
        "These are wall-clock times of the batched decode loop of this "
        "repository, in one Python process on the host that made this report, "
        "at the recorded load averages. The model is a seeded, untrained "
        "decoder, so its tokens are not text. No vLLM, HTTP server, tokenizer, "
        "CUDA, NVIDIA GPU or cloud instance ran. The prices are declared Azure "
        "retail prices, and each cost row applies one of them to the "
        "throughput of this host: it is not the cost of a token on that "
        "instance."
    ),
}
SYNTHETIC_BOUNDARY = {
    "local_engine_this_host": False,
    "synthetic_timing": True,
    **_FALSE_CLAIMS,
    "statement": (
        "A stand-in runner or clock made the tick durations of this report, "
        "so each latency, throughput and cost in it is synthetic. They are not "
        "measurements of this host or of any other host. No vLLM, CUDA, "
        "NVIDIA GPU or cloud instance ran."
    ),
}
RECOMPUTED = (
    "the config through its parser, and its digest",
    "the request mix and its digest, from the SHA-256 draw rule",
    "the closed-loop schedule of each batch size, with a slot simulation of "
    "the verifier's own",
    "the parameter count, with a closed form of the verifier's own",
    "the rotation order of the timed passes and every pass count",
    "each TTFT, TPOT and end-to-end latency, each nearest-rank statistic, "
    "each throughput and its range, and the tick-kind statistics, from the "
    "raw tick durations",
    "each cost row from the declared prices, and each model row with the "
    "verifier's own formulas",
    "the digest and the lengths of the reference outputs",
    "the summary and the SHA-256 seal",
)
CANNOT_RECOMPUTE = (
    "the tick_ns of each pass: checked for form, then used for every "
    "statistic; the CPU that verifies cannot observe them again",
    "the reference outputs: checked for count, length and vocabulary, then "
    "hashed; the verifier has no model to generate them",
    "the model digest, the reference lead and the token check of each pass: "
    "the lead must be above zero, the counts complete and the mismatches zero",
    "the environment, the load averages and the elapsed times: checked for "
    "form and bounds only",
)
# Upper bounds of the canonical JSON bytes of the parts of one report.
_TICK_BYTES = 13
_PASS_BYTES = 256
_SIDE_BYTES = 4096
_TOKEN_BYTES = 5
_REPORT_BYTES = 32768


def verification_scope() -> dict[str, list[str]]:
    """State what the CPU verifier recomputes and what only the run saw."""

    return {"recomputed": list(RECOMPUTED), "cannot_recompute": list(CANNOT_RECOMPUTE)}


def report_bytes_bound(config: ServeLoadConfig) -> int:
    """An upper bound of the canonical JSON bytes of a report of this config.

    The raw tick durations set the size: each timed pass keeps one integer
    of at most 12 digits for each tick of its schedule, since a run ends
    within its budget of at most 900 s.
    """

    requests = build_mix(config)
    plan = config.load
    total = _REPORT_BYTES + 4 * len(canonical_json_bytes(config.to_mapping()))
    total += sum(request.output_tokens for request in requests) * _TOKEN_BYTES
    for size in plan.batch_sizes:
        ticks = len(closed_loop_schedule(requests, size, config.slot_tokens).ticks)
        per_side = _SIDE_BYTES + plan.repeats * (_PASS_BYTES + ticks * _TICK_BYTES)
        total += len(plan.devices) * per_side
    return total


def require_report_size(config: ServeLoadConfig) -> None:
    """Refuse a config whose report could pass the bound of the writer."""

    if report_bytes_bound(config) >= MAX_REPORT_BYTES:
        raise ServeLoadError(
            f"the report of this config could be larger than {MAX_REPORT_BYTES} "
            "bytes: declare fewer requests, batch sizes or repeats"
        )


def outputs_sha256(outputs: tuple[tuple[int, ...], ...]) -> str:
    """SHA-256 of the canonical JSON list of every output token list."""

    return sha256(canonical_json_bytes([list(item) for item in outputs])).hexdigest()


def _side_records(
    config: ServeLoadConfig, result: BenchResult
) -> tuple[list[dict[str, object]], dict]:
    requests = build_mix(config)
    schedules = {
        size: closed_loop_schedule(requests, size, config.slot_tokens)
        for size in config.load.batch_sizes
    }
    count = len(result.sides)
    records = []
    for index, side in enumerate(result.sides):
        passes = [item for item in result.passes if item.side == index]
        visits = []
        for item in passes:
            order = side_order(count, item.repeat)
            visits.append(
                {
                    "repeat": item.repeat,
                    "position": order.index(index),
                    "tick_ns": list(item.tick_ns),
                    "load_before": list(item.load_before),
                    "load_after": list(item.load_after),
                }
            )
        statistics = side_statistics(
            requests, schedules[side.batch_size], [item.tick_ns for item in passes]
        )
        records.append(
            {
                "side": side.name,
                "device": side.device,
                "kv_bytes": result.kv_bytes[index],
                **statistics,
                "passes": visits,
            }
        )
    return records, {"requests": requests, "schedules": schedules}


def _check_result(config: ServeLoadConfig, result: BenchResult) -> None:
    plan = config.load
    if not isinstance(result, BenchResult):
        raise ServeLoadError("the runner must return a BenchResult")
    expected = [
        (device, size) for device in result.devices for size in plan.batch_sizes
    ]
    if [(side.device, side.batch_size) for side in result.sides] != expected:
        raise ServeLoadError("the runner did not run the declared sides")
    order = [
        (index, repeat)
        for repeat in range(plan.repeats)
        for index in side_order(len(result.sides), repeat)
    ]
    if [(item.side, item.repeat) for item in result.passes] != order:
        raise ServeLoadError("the timed passes do not follow the rotation")
    if result.mismatched_passes != 0 or result.checked_passes != (
        result.warmup_passes + len(result.passes)
    ):
        raise ServeLoadError("every pass must be checked, and none may mismatch")
    if result.cpu_threads != plan.cpu_threads:
        raise ServeLoadError("the run used other CPU threads than the config")
    lead = result.reference_margin
    if type(lead) is not float or not math.isfinite(lead) or lead <= 0:
        raise ServeLoadError("the smallest reference lead must be a float above zero")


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
                "batch_size": side["batch_size"],
                "ttft_median_ns": side["ttft"]["median_ns"],
                "ttft_p90_ns": side["ttft"]["p90_ns"],
                "tpot_median_ns": side["tpot"]["median_ns"],
                "tpot_p90_ns": side["tpot"]["p90_ns"],
                "e2e_median_ns": side["e2e"]["median_ns"],
                "e2e_p90_ns": side["e2e"]["p90_ns"],
                "output_tokens_per_second": side["output_tokens_per_second"],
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
        "mismatched_passes": result.mismatched_passes,
        "rows": rows,
        "load_average_before": list(result.load_before),
        "load_average_after": list(result.load_after),
    }


def build_report(
    config: ServeLoadConfig, result: BenchResult, *, runner_is_real: bool
) -> dict[str, object]:
    """Assemble the unsealed report of one bench result."""

    # gloo_report reads os.getloadavg when it loads, so it loads here and not
    # at the top: the verifier imports this module on a host without it.
    from .gloo_report import host_environment

    if not isinstance(config, ServeLoadConfig):
        raise TypeError("config must be a ServeLoadConfig")
    _check_result(config, result)
    measured = runner_is_real and result.timer == TIMER
    label = MEASUREMENT_LABEL if measured else SYNTHETIC_LABEL
    sides, derived = _side_records(config, result)
    requests = derived["requests"]
    reference = result.reference_outputs
    if [len(item) for item in reference] != [r.output_tokens for r in requests]:
        raise ServeLoadError("one reference output of the declared length per request")
    limit = config.load.max_runtime_seconds * NS_PER_SECOND
    if type(result.elapsed_ns) is not int or not 0 < result.elapsed_ns <= limit:
        raise ServeLoadError("the run elapsed time must be within its budget")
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
        "method": {
            "draw": DRAW_RULE,
            "schedule": SCHEDULE_RULE,
            "slots": SLOT_RULE,
            "engine": ENGINE_RULE,
            "tick": TICK_RULE,
            "reference": REFERENCE_RULE,
            "margin": MARGIN_RULE,
            "rotation": ROTATION_RULE,
            "check": CHECK_RULE,
            "metrics": METRIC_RULE,
            "statistics": STATISTICS_RULE,
            "rates": RATE_RULE,
            "cost": COST_RULE,
            "model": MODEL_RULE,
            "load": LOAD_RULE,
        },
        "mix": {
            "requests": len(requests),
            "mix_sha256": mix_sha256(requests),
            "prompt_tokens": sum(len(request.prompt) for request in requests),
            "output_tokens": sum(request.output_tokens for request in requests),
        },
        "model": {
            "parameter_count": result.parameter_count,
            "model_sha256": result.model_sha256,
            "dtype": "float32",
        },
        "reference": {
            "outputs": [list(item) for item in reference],
            "outputs_sha256": outputs_sha256(reference),
            "min_lead": result.reference_margin,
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
            "mismatched_passes": result.mismatched_passes,
        },
        "sides": sides,
        "costs": {
            "boundary": COST_BOUNDARY,
            "rows": cost_rows(config, sides),
        },
        "models": {
            "boundary": MODEL_BOUNDARY,
            "rows": batch_models(
                config, requests, derived["schedules"], result.parameter_count
            ),
        },
        "run": {"max_runtime_ns": limit, "elapsed_ns": result.elapsed_ns},
        "verification": verification_scope(),
        "summary": summarize(label, measured, sides, result),
    }


def measure_report(
    config: ServeLoadConfig,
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
    ``load_average=None`` lets the bench read ``os.getloadavg``.
    """

    require_report_size(config)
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
