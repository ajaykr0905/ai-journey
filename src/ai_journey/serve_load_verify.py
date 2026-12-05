"""Independent verification of sealed Day 87 reports, on the CPU alone.

The verifier never imports torch and never runs the model. It rebuilds
each fact that the config and the raw tick durations fix, with its own
code:

- the seal, the config digest and the request mix, with a SHA-256 draw of
  its own;
- the closed-loop schedule of each batch size, with a slot heap of its
  own in place of the Day 61 tick scheduler, and the parameter count with
  a closed form of its own;
- the rotation positions and the pass counts;
- each TTFT, TPOT and latency, each nearest-rank statistic, each
  throughput and range and the tick-kind statistics;
- each cost row and each model row, with exact fractions of its own;
- the digest and the lengths of the reference outputs, and the summary.

Each section must equal its rebuild as canonical JSON, so 1, 1.0 and true
stay distinct. Besides the label and rule texts of the run, the verifier
uses one module of the run: the config parser checks the bounds.

The CPU cannot observe the run again. ``CANNOT_RECOMPUTE`` in the report
module names those fields: the tick durations, the reference outputs, the
model digest, the reference lead, the token checks, the environment, the
load averages and the elapsed times. The verifier checks their form and
bounds only. It requires every check count to be complete, every mismatch
to be zero and the reference lead to be above zero. The timed passes run
inside the run, so their wall times must sum to less than its elapsed
time, and the run must end within its budget. A matching digest shows
internal consistency. It cannot prove that a timing was observed.
"""

from __future__ import annotations

import heapq
import math
import re
from fractions import Fraction
from hashlib import sha256

from .memory_access_benchmark import TIMER
from .memory_access_plan import canonical_json_bytes
from .memory_access_report import DIGEST_FIELD, report_digest
from .serve_load_bench import CHECK_RULE, LOAD_RULE, ROTATION_RULE
from .serve_load_config import (
    ServeLoadConfig,
    ServeLoadError,
    parse_config,
)
from .serve_load_cost import COST_BOUNDARY, COST_RULE
from .serve_load_mix import DRAW_RULE, SCHEDULE_RULE, SLOT_RULE
from .serve_load_model import MODEL_BOUNDARY, MODEL_RULE
from .serve_load_report import (
    ENGINE_RULE,
    INJECTED_RUNNER,
    MARGIN_RULE,
    MEASUREMENT_BOUNDARY,
    MEASUREMENT_LABEL,
    MEASUREMENT_SCOPE,
    REAL_RUNNER,
    REFERENCE_RULE,
    REPORT_KIND,
    REPORT_SCHEMA_VERSION,
    SYNTHETIC_BOUNDARY,
    SYNTHETIC_LABEL,
    SYNTHETIC_SCOPE,
    TICK_RULE,
    verification_scope,
)
from .serve_load_stats import METRIC_RULE, RATE_RULE, STATISTICS_RULE

_REPORT_FIELDS = {
    "schema_version",
    "kind",
    "measured",
    "measurement_scope",
    "label",
    "evidence_boundary",
    "runner",
    "timer",
    "percentile_method",
    "config",
    "config_sha256",
    "environment",
    "method",
    "mix",
    "model",
    "reference",
    "devices",
    "host_load",
    "checks",
    "sides",
    "costs",
    "models",
    "run",
    "verification",
    "summary",
    DIGEST_FIELD,
}
_ENVIRONMENT_FIELDS = {
    "python_version",
    "python_implementation",
    "numpy_version",
    "torch_version",
    "platform_system",
    "platform_machine",
    "cpu_count",
}
_PASS_FIELDS = {"repeat", "position", "tick_ns", "load_before", "load_after"}
# The CPU side imports torch before any other device, so a skipped MPS side
# can only have one of the MPS reasons of serve_load_bench.device_status.
_SKIP_REASONS = ("pytorch_without_mps", "mps_unavailable")
_TOKEN = re.compile(r"[A-Za-z0-9._+-]{1,64}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_KINDS = ("prefill", "mixed", "decode")
_ELEMENT_BYTES = 4
_NS = 10**9


class ServeLoadVerificationError(ServeLoadError):
    """Raised when a report was read but fails verification."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ServeLoadVerificationError(message)


def _same(given: object, rebuilt: object, section: str) -> None:
    _require(
        canonical_json_bytes(given) == canonical_json_bytes(rebuilt),
        f"{section} does not match its rebuild",
    )


def _draw(seed: int, index: int, field: str, low: int, high: int) -> int:
    digest = sha256(f"{seed}:{index}:{field}".encode("ascii")).digest()
    return low + int.from_bytes(digest[:8], "big") % (high - low + 1)


def _mix(config: ServeLoadConfig) -> list[tuple[list[int], int]]:
    spec = config.requests
    mix = []
    for index in range(spec.count):
        length = _draw(
            spec.seed,
            index,
            "prompt_tokens",
            spec.min_prompt_tokens,
            spec.max_prompt_tokens,
        )
        output = _draw(
            spec.seed,
            index,
            "output_tokens",
            spec.min_output_tokens,
            spec.max_output_tokens,
        )
        prompt = [
            _draw(spec.seed, index, f"token-{k}", 0, config.model.vocab_size - 1)
            for k in range(length)
        ]
        mix.append((prompt, output))
    return mix


def _mix_digest(mix: list[tuple[list[int], int]]) -> str:
    entries = [
        {"request_id": f"r{index:03d}", "prompt": prompt, "output_tokens": output}
        for index, (prompt, output) in enumerate(mix)
    ]
    return sha256(canonical_json_bytes(entries)).hexdigest()


def _schedule(outputs: list[int], batch: int) -> tuple[list[int], list[int]]:
    """Each request takes the slot that frees first, in mix order."""

    free = [0] * batch
    admitted, completed = [], []
    for output in outputs:
        start = heapq.heappop(free)
        admitted.append(start)
        completed.append(start + output - 1)
        heapq.heappush(free, start + output)
    return admitted, completed


def _kinds(admitted: list[int], completed: list[int]) -> list[str]:
    kinds = []
    for tick in range(max(completed) + 1):
        joins = any(first == tick for first in admitted)
        runs = any(first < tick <= last for first, last in zip(admitted, completed))
        _require(joins or runs, "a schedule tick has no request")
        kinds.append("mixed" if joins and runs else "prefill" if joins else "decode")
    return kinds


def _rank(values: list[int], percentile: int) -> int:
    ordered = sorted(values)
    return ordered[-(-percentile * len(ordered) // 100) - 1]


def _summary(values: list[int]) -> dict[str, int]:
    _require(
        bool(values) and all(type(value) is int and value > 0 for value in values),
        "statistics need positive integer nanoseconds",
    )
    p25, p75 = _rank(values, 25), _rank(values, 75)
    return {
        "count": len(values),
        "min_ns": min(values),
        "p25_ns": p25,
        "median_ns": _rank(values, 50),
        "p75_ns": p75,
        "max_ns": max(values),
        "iqr_ns": p75 - p25,
        "p90_ns": _rank(values, 90),
    }


def _parameters(config: ServeLoadConfig) -> int:
    spec = config.model
    width, expansion = spec.embedding_dim, spec.feed_forward_expansion
    embeddings = spec.vocab_size * width * 2 + spec.block_size * width
    block = 4 * width * width + 4 * width  # query, key, value, projection
    block += 2 * expansion * width * width + (expansion + 1) * width  # MLP
    block += 4 * width  # two layer norms
    return embeddings + spec.layer_count * block + 2 * width


def _floats(value: object, label: str) -> list[float]:
    _require(
        type(value) is list
        and len(value) == 3
        and all(
            type(item) is float and math.isfinite(item) and item >= 0 for item in value
        ),
        f"{label} must be three nonnegative floats",
    )
    return value


def _check_labels(report: dict) -> bool:
    measured = report["measured"]
    _require(type(measured) is bool, "measured must be a boolean")
    if measured:
        _require(report["timer"] == TIMER, "a measurement needs the host timer")
        _require(report["runner"] == REAL_RUNNER, "a measurement needs the real runner")
        _same(report["evidence_boundary"], MEASUREMENT_BOUNDARY, "evidence_boundary")
    else:
        _require(
            report["timer"] in (TIMER, "injected")
            and report["runner"] in (REAL_RUNNER, INJECTED_RUNNER)
            and (report["timer"] != TIMER or report["runner"] != REAL_RUNNER),
            "a synthetic report needs an injected runner or clock",
        )
        _same(report["evidence_boundary"], SYNTHETIC_BOUNDARY, "evidence_boundary")
    _require(
        report["label"] == (MEASUREMENT_LABEL if measured else SYNTHETIC_LABEL)
        and report["measurement_scope"]
        == (MEASUREMENT_SCOPE if measured else SYNTHETIC_SCOPE),
        "the label and scope must match the measured flag",
    )
    return measured


def _check_environment(environment: object) -> None:
    _require(
        type(environment) is dict and set(environment) == _ENVIRONMENT_FIELDS,
        "environment fields do not match the schema",
    )
    for key, value in environment.items():
        if key == "cpu_count":
            _require(
                value is None or (type(value) is int and value > 0),
                "cpu_count must be a positive integer or null",
            )
        else:
            _require(
                type(value) is str
                and (value == "unknown" or _TOKEN.fullmatch(value) is not None),
                f"environment {key} must be a short token",
            )


def _check_reference(reference: object, mix: list, config: ServeLoadConfig) -> None:
    _require(
        type(reference) is dict
        and set(reference) == {"outputs", "outputs_sha256", "min_lead"},
        "reference fields do not match the schema",
    )
    outputs = reference["outputs"]
    vocab = config.model.vocab_size
    _require(
        type(outputs) is list
        and len(outputs) == len(mix)
        and all(
            type(output) is list
            and len(output) == length
            and all(type(token) is int and 0 <= token < vocab for token in output)
            for output, (_, length) in zip(outputs, mix)
        ),
        "the reference needs one in-vocabulary output of the declared length "
        "for each request",
    )
    _require(
        reference["outputs_sha256"]
        == sha256(canonical_json_bytes(outputs)).hexdigest(),
        "the reference outputs do not match their digest",
    )
    lead = reference["min_lead"]
    _require(
        type(lead) is float and math.isfinite(lead) and lead > 0,
        "min_lead must be a finite float above zero",
    )


def _check_devices(devices: object, config: ServeLoadConfig) -> list[str]:
    _require(
        type(devices) is dict and set(devices) == {"run", "skipped", "cpu_threads"},
        "devices fields do not match the schema",
    )
    run, skipped = devices["run"], devices["skipped"]
    declared = list(config.load.devices)
    _require(
        type(run) is list
        and bool(run)
        and run[0] == "cpu"
        and run == [device for device in declared if device in run],
        "the run devices must start with cpu and follow the config",
    )
    _require(
        type(skipped) is dict
        and set(skipped) == set(declared) - set(run)
        and all(
            type(reason) is str and reason in _SKIP_REASONS
            for reason in skipped.values()
        ),
        "each declared device that did not run needs a known reason",
    )
    _require(
        devices["cpu_threads"] == config.load.cpu_threads
        and type(devices["cpu_threads"]) is int,
        "the run must use the declared CPU threads",
    )
    return run


def _side(
    side: object,
    index: int,
    device: str,
    batch: int,
    config: ServeLoadConfig,
    mix: list,
    count: int,
) -> int:
    """Check one side against its rebuild; return the sum of its pass walls."""

    _require(type(side) is dict, "a side must be an object")
    name = f"{device}-batch-{batch}"
    outputs = [output for _, output in mix]
    admitted, completed = _schedule(outputs, batch)
    kinds = _kinds(admitted, completed)
    passes = side.get("passes")
    repeats = config.load.repeats
    _require(
        type(passes) is list and len(passes) == repeats,
        f"{name}: one pass for each repeat",
    )
    pooled = {"ttft_ns": [], "tpot_ns": [], "e2e_ns": []}
    by_kind = {kind: [] for kind in _KINDS}
    walls = []
    for repeat, item in enumerate(passes):
        _require(
            type(item) is dict and set(item) == _PASS_FIELDS,
            f"{name}: pass fields do not match the schema",
        )
        _require(
            item["repeat"] == repeat
            and type(item["repeat"]) is int
            and item["position"] == (index - repeat) % count
            and type(item["position"]) is int,
            f"{name}: pass {repeat} breaks the rotation",
        )
        ticks = item["tick_ns"]
        _require(
            type(ticks) is list
            and len(ticks) == len(kinds)
            and all(type(value) is int and value > 0 for value in ticks),
            f"{name}: pass {repeat} needs one positive duration for each tick",
        )
        _floats(item["load_before"], f"{name} load_before")
        _floats(item["load_after"], f"{name} load_after")
        ends, total = [], 0
        for value in ticks:
            total += value
            ends.append(total)
        for first, last, output in zip(admitted, completed, outputs):
            send = ends[first - 1] if first else 0
            pooled["ttft_ns"].append(ends[first] - send)
            pooled["tpot_ns"].append((ends[last] - ends[first]) // (output - 1))
            pooled["e2e_ns"].append(ends[last] - send)
        for kind, value in zip(kinds, ticks):
            by_kind[kind].append(value)
        walls.append(total)
    tokens = sum(outputs)
    wall = _summary(walls)
    spec = config.model
    rebuilt = {
        "side": name,
        "device": device,
        "kv_bytes": 2
        * spec.layer_count
        * batch
        * config.slot_tokens
        * spec.embedding_dim
        * _ELEMENT_BYTES,
        "batch_size": batch,
        "ticks": len(kinds),
        "output_tokens": tokens,
        "tokens_per_tick": tokens / len(kinds),
        "timed_passes": repeats,
        "ttft": _summary(pooled["ttft_ns"]),
        "tpot": _summary(pooled["tpot_ns"]),
        "e2e": _summary(pooled["e2e_ns"]),
        "wall": wall,
        "output_tokens_per_second": tokens * _NS / wall["median_ns"],
        "output_tokens_per_second_range": [
            tokens * _NS / wall["p75_ns"],
            tokens * _NS / wall["p25_ns"],
        ],
        "tick_kinds": {
            kind: {"ticks_per_pass": len(values) // repeats, **_summary(values)}
            for kind, values in by_kind.items()
            if values
        },
        "passes": passes,
    }
    _same(side, rebuilt, f"side {name}")
    return sum(walls)


def _usd(hourly: Fraction, tokens: int, wall_ns: int) -> float:
    return float(hourly * wall_ns * 10**6 / (tokens * 3600 * _NS))


def _cost_rows(config: ServeLoadConfig, sides: list[dict]) -> list[dict]:
    rows = []
    for price in config.prices:
        hourly = Fraction(price.usd_per_hour.value)
        for side in sides:
            tokens, wall = side["output_tokens"], side["wall"]
            rows.append(
                {
                    "price": price.key,
                    "side": side["side"],
                    "device": side["device"],
                    "batch_size": side["batch_size"],
                    "usd_per_hour": price.usd_per_hour.value,
                    "output_tokens_per_hour": tokens * 3600 * _NS / wall["median_ns"],
                    "usd_per_million_output_tokens": _usd(
                        hourly, tokens, wall["median_ns"]
                    ),
                    "usd_per_million_output_tokens_range": [
                        _usd(hourly, tokens, wall["p25_ns"]),
                        _usd(hourly, tokens, wall["p75_ns"]),
                    ],
                }
            )
    return rows


def _model_rows(config: ServeLoadConfig, mix: list, parameters: int) -> list[dict]:
    spec = config.model
    slot = config.slot_tokens
    per_token = 2 * spec.layer_count * spec.embedding_dim * _ELEMENT_BYTES
    outputs = [output for _, output in mix]
    rows = []
    for batch in config.load.batch_sizes:
        admitted, completed = _schedule(outputs, batch)
        resident = []
        for tick in range(max(completed) + 1):
            resident.append(
                sum(
                    len(prompt) + tick - first
                    for (prompt, _), first, last in zip(mix, admitted, completed)
                    if first <= tick <= last
                )
            )
        flops = 2 * parameters * batch + 4 * spec.layer_count * batch * (
            spec.embedding_dim * slot
        )
        weights = parameters * _ELEMENT_BYTES
        traffic = weights + per_token * slot * batch
        rows.append(
            {
                "batch_size": batch,
                "kv_bytes_per_token": per_token,
                "kv_allocated_bytes": per_token * slot * batch,
                "kv_peak_resident_tokens": max(resident),
                "kv_mean_resident_fraction": float(
                    Fraction(sum(resident), len(resident) * batch * slot)
                ),
                "decode_step_flops": flops,
                "decode_step_bytes": traffic,
                "decode_flops_per_byte": float(Fraction(flops, traffic)),
                "weight_bytes_per_output_token": float(Fraction(weights, batch)),
            }
        )
    return rows


def _summary_section(report: dict, label: str, measured: bool) -> dict:
    rows = []
    for side in report["sides"]:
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
                "load_average_first_pass": side["passes"][0]["load_before"],
                "load_average_last_pass": side["passes"][-1]["load_after"],
            }
        )
    checks = report["checks"]
    return {
        "label": label,
        "measured": measured,
        "devices": report["devices"]["run"],
        "skipped": report["devices"]["skipped"],
        "timed_passes": checks["timed_passes"],
        "checked_passes": checks["checked_passes"],
        "mismatched_passes": checks["mismatched_passes"],
        "rows": rows,
        "load_average_before": report["host_load"]["before"],
        "load_average_after": report["host_load"]["after"],
    }


def verify_report(
    report: object, *, config: ServeLoadConfig | None = None
) -> dict[str, object]:
    """Verify one sealed report; return its summary with its digest and scope.

    ``config`` binds the report to the config that it must come from.
    """

    _require(type(report) is dict, "a report must be a JSON object")
    _require(
        report.get(DIGEST_FIELD) == report_digest(report),
        "the report digest does not match its content",
    )
    _require(set(report) == _REPORT_FIELDS, "report fields do not match the schema")
    _require(
        report["schema_version"] == REPORT_SCHEMA_VERSION
        and type(report["schema_version"]) is int
        and report["kind"] == REPORT_KIND,
        "unsupported report schema or kind",
    )
    measured = _check_labels(report)
    try:
        parsed = parse_config(report["config"])
    except ServeLoadError as error:
        raise ServeLoadVerificationError(f"the report config: {error}") from error
    _same(report["config"], parsed.to_mapping(), "config")
    _require(
        report["config_sha256"] == parsed.fingerprint(),
        "the config digest does not match the config",
    )
    if config is not None:
        _require(
            isinstance(config, ServeLoadConfig)
            and config.fingerprint() == parsed.fingerprint(),
            "the report comes from another config",
        )
    _require(
        report["percentile_method"] == STATISTICS_RULE,
        "the percentile method is not the rule of this lab",
    )
    _same(
        report["method"],
        {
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
        "method",
    )
    _check_environment(report["environment"])
    mix = _mix(parsed)
    _same(
        report["mix"],
        {
            "requests": len(mix),
            "mix_sha256": _mix_digest(mix),
            "prompt_tokens": sum(len(prompt) for prompt, _ in mix),
            "output_tokens": sum(output for _, output in mix),
        },
        "mix",
    )
    model = report["model"]
    parameters = _parameters(parsed)
    _require(
        type(model) is dict
        and set(model) == {"parameter_count", "model_sha256", "dtype"}
        and type(model["model_sha256"]) is str
        and _SHA256.fullmatch(model["model_sha256"]) is not None,
        "model fields do not match the schema",
    )
    _same(
        model,
        {
            "parameter_count": parameters,
            "model_sha256": model["model_sha256"],
            "dtype": "float32",
        },
        "model",
    )
    _check_reference(report["reference"], mix, parsed)
    run_devices = _check_devices(report["devices"], parsed)
    load = report["host_load"]
    _require(
        type(load) is dict
        and set(load) == {"source", "before", "after"}
        and load["source"] == LOAD_RULE,
        "host_load fields do not match the schema",
    )
    _floats(load["before"], "host_load before")
    _floats(load["after"], "host_load after")
    sides = [
        (device, size) for device in run_devices for size in parsed.load.batch_sizes
    ]
    plan = parsed.load
    _same(
        report["checks"],
        {
            "warmup_passes": plan.warmup * len(sides),
            "timed_passes": plan.repeats * len(sides),
            "checked_passes": (plan.warmup + plan.repeats) * len(sides),
            "mismatched_passes": 0,
        },
        "checks",
    )
    records = report["sides"]
    _require(
        type(records) is list and len(records) == len(sides),
        "one side for each run device and batch size",
    )
    timed = sum(
        _side(record, index, device, size, parsed, mix, len(sides))
        for index, (record, (device, size)) in enumerate(zip(records, sides))
    )
    costs = report["costs"]
    _require(
        type(costs) is dict
        and set(costs) == {"boundary", "rows"}
        and costs["boundary"] == COST_BOUNDARY,
        "cost fields do not match the schema",
    )
    _same(costs["rows"], _cost_rows(parsed, records), "costs")
    models = report["models"]
    _require(
        type(models) is dict
        and set(models) == {"boundary", "rows"}
        and models["boundary"] == MODEL_BOUNDARY,
        "model row fields do not match the schema",
    )
    _same(models["rows"], _model_rows(parsed, mix, parameters), "models")
    run = report["run"]
    limit = plan.max_runtime_seconds * _NS
    _require(
        type(run) is dict
        and set(run) == {"max_runtime_ns", "elapsed_ns"}
        and run["max_runtime_ns"] == limit
        and type(run["max_runtime_ns"]) is int
        and type(run["elapsed_ns"]) is int
        and timed < run["elapsed_ns"] <= limit,
        "the timed passes must fit inside a run that ends within its budget",
    )
    _same(report["verification"], verification_scope(), "verification")
    label = report["label"]
    _same(report["summary"], _summary_section(report, label, measured), "summary")
    return {
        **report["summary"],
        "report_sha256": report[DIGEST_FIELD],
        "scope": report["measurement_scope"],
    }
