"""Run the Day 88 speculative decoding lab and seal one report of every side.

A run picks the devices, runs ``spec_decode_bench.run_bench`` and keeps its
raw times and its acceptance traces. Every statistic, acceptance figure,
speedup and model row of the report is derived from those, the declared
config and the reference outputs, so the independent verifier can derive
them again. The n-gram traces are a function of the reference outputs, so
the verifier draws them again too.

The model rows apply ``inference_speculative.SpeculativePlan`` to the
draft-model sides. The plan assumes ``k`` drafts in every step and an
independent acceptance at the measured rate, and its textbook speedup
assumes that a verify pass costs one plain step. The rows set that model
beside the measured parts. They are a model, not a measurement.

Only ``run_bench`` with the host timer makes a measurement. Any other
runner or clock makes a report labeled synthetic. The SHA-256 seal follows
``memory_access_report``. It detects drift and tampering. It is not a
signature, and it cannot prove that a timing was observed.

Torch loads only inside ``run_bench``, and the load averages are read only
when a run starts, so this module and the verifier import on a host
without torch or ``os.getloadavg``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from fractions import Fraction
from hashlib import sha256

from .inference_speculative import SpeculativePlan
from .memory_access_benchmark import TIMER
from .memory_access_plan import canonical_json_bytes
from .memory_access_report import seal_report
from .memory_access_report_io import MAX_REPORT_BYTES
from .serve_load_bench import LOAD_RULE, ROTATION_RULE
from .serve_load_report import MARGIN_RULE
from .spec_decode_bench import (
    CHECK_RULE,
    NS_PER_SECOND,
    BenchResult,
    run_bench,
    side_order,
    sides_of,
)
from .spec_decode_config import SpecDecodeConfig, SpecDecodeError, parameter_count
from .spec_decode_mix import KINDS, MIX_RULE, MixRequest, build_mix, mix_sha256
from .spec_decode_ngram import NGRAM_RULE, ngram_match
from .spec_decode_stats import (
    ACCEPTANCE_RULE,
    METRIC_RULE,
    SPEEDUP_RULE,
    STATISTICS_RULE,
    acceptance,
    side_statistics,
    speedup_parts,
)

REPORT_SCHEMA_VERSION = 1
REPORT_KIND = "speculative_decoding_measurement"
MEASUREMENT_SCOPE = "local_engine_this_host"
SYNTHETIC_SCOPE = "synthetic_runner"
MEASUREMENT_LABEL = "host-specific in-process speculative decoding measurement"
SYNTHETIC_LABEL = "synthetic timing, not a measurement"
REAL_RUNNER = "spec_decode_bench.run_bench"
INJECTED_RUNNER = "injected"
BREAK_EVEN_GRID = 1000
# The method texts of the engine, which imports torch, live here, so the
# verifier can compare them on a host without torch.
ENGINE_RULE = (
    "spec_decode_engine.VerifyEngine: one Day 87 SlotEngine slot of "
    "slot_tokens keys and values in each layer; a prefill runs the prompt; an "
    "extend pass runs m tokens of one sequence at their positions, writes "
    "their keys and values and masks every key after each query; the next "
    "token is the argmax; requests run one after another"
)
STEP_RULE = (
    "a step drafts d = min(k, r - 1) tokens or fewer, r the tokens the request "
    "still needs; the n-gram drafter uses max_model_len = slot_tokens and the "
    "prompt_lookup_min and prompt_lookup_max of the config; "
    "one extend pass of the target runs the last accepted token "
    "and the d drafts; the longest prefix of drafts equal to the target argmax "
    "is accepted, then the target token after it; Tensor.tolist() copies the "
    "drafts and the target tokens to host memory, which waits for the device; "
    "the clock reads time.perf_counter_ns() at the request start, after its "
    "first token, after each draft phase and after each verify phase"
)
ROLLBACK_RULE = (
    "after a step, the target slot keeps the keys and values of the context "
    "and the accepted drafts, and the draft slot keeps those that the draft "
    "model ran; the rollback moves the valid length only; the next pass "
    "writes over the stale rows before any query can see them, and the mask "
    "hides them until then"
)
DRAFT_RULE = (
    "spec_decode_engine.ModelDrafter: a seeded, untrained, smaller decoder in "
    "its own slot; it prefills the prompt with the target; a proposal runs the "
    "context tokens after its valid length in one extend pass, then one-token "
    "passes, and returns exactly d greedy drafts"
)
REFERENCE_RULE = (
    "transformer_cache.generate_cached(model, prompt, new_tokens=n, top_k=1, "
    "seed=0) on the CPU, one request at a time: plain greedy decoding of the "
    "target; every warmup and timed pass of every side must return each "
    "output equal to it token for token"
)
MODEL_RULE = (
    "for each draft-model side: p = accepted / drafted tokens; "
    "iid_tokens_per_step = inference_speculative.SpeculativePlan(k, p)."
    "expected_output_tokens_per_target_pass, or 1 when p = 0; "
    "draft_cost_per_token = draft_ns / drafted tokens / plain_step_ns; "
    "textbook_speedup = iid_tokens_per_step / (1 + k * draft_cost_per_token), "
    "which assumes that a verify pass costs one plain step; "
    "break_even_acceptance = the smallest i / 1000 whose "
    "iid_tokens_per_step reaches the measured step_cost, or null"
)
LOOKUP_RULE = (
    "for each k, the n-gram drafter runs again over the reference outputs; a "
    "verify step drafts from the prompt when its first draft token lies in the "
    "prompt, else from the output; each request kind and source counts its "
    "verify steps, drafted tokens and accepted tokens"
)
MODEL_BOUNDARY = (
    "An analytical model with measured inputs. It assumes k drafts in every "
    "step and an independent acceptance at the measured rate. No clock or "
    "device measured these numbers."
)
_FALSE_CLAIMS = {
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
        "These are wall-clock times of the speculative decode loop of this "
        "repository, in one Python process on the host that made this report, "
        "at the recorded load averages. The target and the draft model are "
        "seeded, untrained decoders, so their tokens are not text. The draft "
        "model learned nothing from the target, so a draft passes only by "
        "chance. No vLLM, HTTP server, tokenizer, CUDA, NVIDIA GPU or cloud "
        "instance ran."
    ),
}
SYNTHETIC_BOUNDARY = {
    "local_engine_this_host": False,
    "synthetic_timing": True,
    **_FALSE_CLAIMS,
    "statement": (
        "A stand-in runner or clock made the times of this report, so each "
        "latency and speedup in it is synthetic. They are not measurements of "
        "this host or of any other host. No vLLM, CUDA, NVIDIA GPU or cloud "
        "instance ran."
    ),
}
RECOMPUTED = (
    "the config through its parser, and its digest",
    "the request mix and its digest, from the SHA-256 draw rule",
    "both parameter counts, with a closed form of the verifier's own",
    "the sides, the rotation positions of the timed passes and every pass count",
    "each plain and n-gram trace and each lookup source count, from the "
    "reference outputs and a direct n-gram search of the verifier's own",
    "each draft length of a draft-model trace, from its accepted counts",
    "the acceptance figures of each side, from its trace",
    "each TTFT, TPOT and end-to-end latency, each nearest-rank statistic and "
    "each pass sum, from the raw times",
    "each speedup and its parts and each model row, with exact fractions of "
    "the verifier's own",
    "the digest and the lengths of the reference outputs",
    "the summary and the SHA-256 seal",
)
CANNOT_RECOMPUTE = (
    "the raw times of each pass: checked for form, then used for every "
    "statistic; the CPU that verifies cannot observe them again",
    "the reference outputs: checked for count, length and vocabulary, then "
    "hashed; the verifier has no model to generate them",
    "the accepted counts of each draft-model trace: checked against the token "
    "identity only; the verifier has no draft model to propose the drafts",
    "the model digests, the reference lead and the token check of each pass: "
    "the lead must be above zero, the counts complete and the mismatches zero",
    "the environment, the load averages and the elapsed times: checked for "
    "form and bounds only",
)
# Upper bounds of the canonical JSON bytes of the parts of one report.
_TIME_BYTES = 40
_PASS_BYTES = 256
_STEP_BYTES = 6
_SIDE_BYTES = 8192
_TOKEN_BYTES = 5
_REPORT_BYTES = 49152


def verification_scope() -> dict[str, list[str]]:
    """State what the CPU verifier recomputes and what only the run saw."""

    return {"recomputed": list(RECOMPUTED), "cannot_recompute": list(CANNOT_RECOMPUTE)}


def method() -> dict[str, str]:
    """Every rule text of the run, keyed by the step that it describes."""

    return {
        "mix": MIX_RULE,
        "engine": ENGINE_RULE,
        "step": STEP_RULE,
        "rollback": ROLLBACK_RULE,
        "draft_model": DRAFT_RULE,
        "ngram": NGRAM_RULE,
        "reference": REFERENCE_RULE,
        "margin": MARGIN_RULE,
        "rotation": ROTATION_RULE,
        "check": CHECK_RULE,
        "metrics": METRIC_RULE,
        "statistics": STATISTICS_RULE,
        "acceptance": ACCEPTANCE_RULE,
        "lookup": LOOKUP_RULE,
        "speedup": SPEEDUP_RULE,
        "model": MODEL_RULE,
        "load": LOAD_RULE,
    }


def lookup_sources(
    config: SpecDecodeConfig,
    requests: tuple[MixRequest, ...],
    outputs: tuple[tuple[int, ...], ...],
) -> list[dict[str, object]]:
    """Count the n-gram drafts that start in the prompt and in the output.

    A draft passes only when the target repeats what followed the match. So
    the split shows which part of the context gave the accepted drafts.
    """

    window = config.ngram
    rows = []
    for k in config.load.draft_tokens:
        counts = {
            kind: {
                source: {"verify_steps": 0, "drafted_tokens": 0, "accepted_tokens": 0}
                for source in ("prompt", "output")
            }
            for kind in KINDS
        }
        for request, output in zip(requests, outputs, strict=True):
            emitted = 1
            while emitted < request.output_tokens:
                width = min(k, request.output_tokens - emitted - 1)
                start, drafts = ngram_match(
                    [*request.prompt, *output[:emitted]],
                    min_n=window.prompt_lookup_min,
                    max_n=window.prompt_lookup_max,
                    k=width,
                    max_model_len=config.slot_tokens,
                )
                count = 0
                while count < len(drafts) and drafts[count] == output[emitted + count]:
                    count += 1
                if drafts:
                    source = "prompt" if start < len(request.prompt) else "output"
                    cell = counts[request.kind][source]
                    cell["verify_steps"] += 1
                    cell["drafted_tokens"] += len(drafts)
                    cell["accepted_tokens"] += count
                emitted += count + 1
        rows.append({"draft_tokens": k, **counts})
    return rows


def report_bytes_bound(config: SpecDecodeConfig) -> int:
    """An upper bound of the canonical JSON bytes of a report of this config.

    The raw times and the traces set the size. Each timed pass keeps three
    integers of at most 12 digits for each request, since a run ends within
    its budget of at most 900 s, and each step of a trace keeps two short
    integers.
    """

    requests = build_mix(config)
    plan = config.load
    sides = len(sides_of(config, plan.devices))
    steps = sum(request.output_tokens - 1 for request in requests)
    total = _REPORT_BYTES + 4 * len(canonical_json_bytes(config.to_mapping()))
    total += sum(request.output_tokens for request in requests) * _TOKEN_BYTES
    per_side = _SIDE_BYTES + steps * _STEP_BYTES + 64 * len(requests)
    per_side += plan.repeats * (_PASS_BYTES + len(requests) * _TIME_BYTES)
    return total + sides * per_side


def require_report_size(config: SpecDecodeConfig) -> None:
    """Refuse a config whose report could pass the bound of the writer."""

    if report_bytes_bound(config) >= MAX_REPORT_BYTES:
        raise SpecDecodeError(
            f"the report of this config could be larger than {MAX_REPORT_BYTES} "
            "bytes: declare fewer requests, draft lengths or repeats"
        )


def outputs_sha256(outputs: tuple[tuple[int, ...], ...]) -> str:
    """SHA-256 of the canonical JSON list of every output token list."""

    return sha256(canonical_json_bytes([list(item) for item in outputs])).hexdigest()


def _side_records(config: SpecDecodeConfig, result: BenchResult) -> list[dict]:
    requests = build_mix(config)
    count = len(result.sides)
    records = []
    for index, side in enumerate(result.sides):
        passes = [item for item in result.passes if item.side == index]
        trace = result.traces[index]
        records.append(
            {
                "side": side.name,
                "device": side.device,
                "drafter": side.drafter,
                "draft_tokens": side.draft_tokens,
                "trace": [
                    {"drafted": list(drafted), "accepted": list(accepted)}
                    for drafted, accepted in trace
                ],
                "acceptance": acceptance(requests, trace, side.draft_tokens),
                **side_statistics(requests, [item.times for item in passes]),
                "passes": [
                    {
                        "repeat": item.repeat,
                        "position": side_order(count, item.repeat).index(index),
                        "times": [list(triple) for triple in item.times],
                        "load_before": list(item.load_before),
                        "load_after": list(item.load_after),
                    }
                    for item in passes
                ],
            }
        )
    return records


def speedups(records: list[dict], repeats: int) -> list[dict[str, object]]:
    """The speedup parts of each speculative side over its plain side."""

    plain = {
        record["device"]: record for record in records if record["drafter"] == "none"
    }
    return [
        speedup_parts(plain[record["device"]], record, repeats)
        for record in records
        if record["drafter"] != "none"
    ]


def _plan_figures(
    draft_tokens: int, accepted: int, drafted: int, draft_cost: Fraction
) -> tuple[Fraction, Fraction]:
    """The i.i.d. tokens per step and the textbook speedup of SpeculativePlan.

    A plan needs a positive acceptance. At ``p = 0`` a step returns one
    token, and the textbook speedup is ``1 / (1 + k * draft_cost)``.
    """

    if accepted == 0:
        return Fraction(1), 1 / (1 + draft_tokens * draft_cost)
    plan = SpeculativePlan(draft_tokens, accepted, drafted)
    return plan.expected_output_tokens_per_target_pass, plan.expected_speedup_bound(
        draft_cost_numerator=draft_cost.numerator,
        draft_cost_denominator=draft_cost.denominator,
    )


def model_rows(records: list[dict], parts: list[dict], repeats: int) -> list[dict]:
    """Set the SpeculativePlan model beside each measured draft-model side.

    A side that drafted no token has no acceptance to model, so it has no
    row.
    """

    plain = {
        record["device"]: record for record in records if record["drafter"] == "none"
    }
    by_side = {row["side"]: row for row in parts}
    rows = []
    for record in records:
        figures = record["acceptance"]["all"]
        drafted, accepted = figures["drafted_tokens"], figures["accepted_tokens"]
        if record["drafter"] != "draft-model" or drafted == 0:
            continue
        reference = plain[record["device"]]
        k = record["draft_tokens"]
        plain_steps = reference["acceptance"]["all"]["steps"] * repeats
        plain_ns = reference["totals"]["draft_ns"] + reference["totals"]["verify_ns"]
        steps = figures["steps"] * repeats
        draft_cost = Fraction(
            record["totals"]["draft_ns"] * plain_steps, drafted * repeats * plain_ns
        )
        step_cost = Fraction(
            (record["totals"]["draft_ns"] + record["totals"]["verify_ns"])
            * plain_steps,
            steps * plain_ns,
        )
        expected, textbook = _plan_figures(k, accepted, drafted, draft_cost)
        grid = next(
            (
                Fraction(numerator, BREAK_EVEN_GRID)
                for numerator in range(1, BREAK_EVEN_GRID + 1)
                if SpeculativePlan(
                    k, numerator, BREAK_EVEN_GRID
                ).expected_output_tokens_per_target_pass
                >= step_cost
            ),
            None,
        )
        rows.append(
            {
                "side": record["side"],
                "draft_tokens": k,
                "acceptance_rate": figures["acceptance_rate"],
                "iid_tokens_per_step": float(expected),
                "measured_tokens_per_step": figures["tokens_per_step"],
                "draft_cost_per_token": float(draft_cost),
                "textbook_speedup": float(textbook),
                "measured_step_cost": by_side[record["side"]]["step_cost"],
                "measured_speedup": by_side[record["side"]]["pooled_speedup"],
                "break_even_acceptance": None if grid is None else float(grid),
            }
        )
    return rows


def _check_result(config: SpecDecodeConfig, result: BenchResult) -> None:
    plan = config.load
    if not isinstance(result, BenchResult):
        raise SpecDecodeError("the runner must return a BenchResult")
    if result.sides != sides_of(config, result.devices):
        raise SpecDecodeError("the runner did not run the declared sides")
    order = [
        (index, repeat)
        for repeat in range(plan.repeats)
        for index in side_order(len(result.sides), repeat)
    ]
    if [(item.side, item.repeat) for item in result.passes] != order:
        raise SpecDecodeError("the timed passes do not follow the rotation")
    if result.mismatched_passes != 0 or result.checked_passes != (
        result.warmup_passes + len(result.passes)
    ):
        raise SpecDecodeError("every pass must be checked, and none may mismatch")
    if len(result.traces) != len(result.sides):
        raise SpecDecodeError("the runner must keep one trace for each side")
    if result.cpu_threads != plan.cpu_threads:
        raise SpecDecodeError("the run used other CPU threads than the config")
    lead = result.reference_margin
    if type(lead) is not float or not math.isfinite(lead) or lead <= 0:
        raise SpecDecodeError("the smallest reference lead must be a float above zero")


def summarize(
    label: str, measured: bool, records: list[dict], parts: list[dict], result
) -> dict[str, object]:
    """Reduce a run to the numbers that a reader checks first."""

    speedup = {row["side"]: row["speedup"] for row in parts}
    rows = []
    for record in records:
        figures = record["acceptance"]["all"]
        passes = record["passes"]
        rows.append(
            {
                "side": record["side"],
                "device": record["device"],
                "drafter": record["drafter"],
                "draft_tokens": record["draft_tokens"],
                "acceptance_rate": figures["acceptance_rate"],
                "mean_acceptance_length": figures["mean_acceptance_length"],
                "ttft_median_ns": record["ttft"]["median_ns"],
                "tpot_median_ns": record["tpot"]["median_ns"],
                "tpot_p90_ns": record["tpot"]["p90_ns"],
                "e2e_median_ns": record["e2e"]["median_ns"],
                "e2e_p90_ns": record["e2e"]["p90_ns"],
                "speedup": speedup.get(record["side"]),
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
    config: SpecDecodeConfig, result: BenchResult, *, runner_is_real: bool
) -> dict[str, object]:
    """Assemble the unsealed report of one bench result."""

    # gloo_report reads os.getloadavg when it loads, so it loads here and not
    # at the top: the verifier imports this module on a host without it.
    from .gloo_report import host_environment

    if not isinstance(config, SpecDecodeConfig):
        raise TypeError("config must be a SpecDecodeConfig")
    _check_result(config, result)
    measured = runner_is_real and result.timer == TIMER
    label = MEASUREMENT_LABEL if measured else SYNTHETIC_LABEL
    requests = build_mix(config)
    reference = result.reference_outputs
    if [len(item) for item in reference] != [r.output_tokens for r in requests]:
        raise SpecDecodeError("one reference output of the declared length per request")
    if (result.target_parameters, result.draft_parameters) != (
        parameter_count(config.target),
        parameter_count(config.draft),
    ):
        raise SpecDecodeError("the runner built models of other sizes")
    limit = config.load.max_runtime_seconds * NS_PER_SECOND
    if type(result.elapsed_ns) is not int or not 0 < result.elapsed_ns <= limit:
        raise SpecDecodeError("the run elapsed time must be within its budget")
    records = _side_records(config, result)
    parts = speedups(records, config.load.repeats)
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
        "mix": {
            "requests": len(requests),
            "mix_sha256": mix_sha256(requests),
            "prompt_tokens": sum(len(request.prompt) for request in requests),
            "output_tokens": sum(request.output_tokens for request in requests),
            "kinds": {
                kind: sum(request.kind == kind for request in requests)
                for kind in KINDS
            },
        },
        "models": {
            "target": {
                "parameter_count": result.target_parameters,
                "model_sha256": result.target_sha256,
                "dtype": "float32",
            },
            "draft": {
                "parameter_count": result.draft_parameters,
                "model_sha256": result.draft_sha256,
                "dtype": "float32",
            },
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
        "sides": records,
        "speedups": parts,
        "lookup_sources": lookup_sources(config, requests, reference),
        "model": {
            "boundary": MODEL_BOUNDARY,
            "rows": model_rows(records, parts, config.load.repeats),
        },
        "run": {"max_runtime_ns": limit, "elapsed_ns": result.elapsed_ns},
        "verification": verification_scope(),
        "summary": summarize(label, measured, records, parts, result),
    }


def measure_report(
    config: SpecDecodeConfig,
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
