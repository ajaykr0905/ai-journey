"""Independent verification of sealed Day 88 reports, on the CPU alone.

The verifier never imports torch and never runs a model. It rebuilds each
fact that the config, the reference outputs and the raw times fix, with
code of its own:

- the seal, the config digest and the request mix, with a SHA-256 draw of
  its own;
- both parameter counts, with a closed form of its own;
- the sides, the rotation positions and the pass counts;
- each plain trace, and each n-gram trace with a direct n-gram search of
  its own over the reference outputs. That search tries every suffix
  length and start, where the run uses the KMP port of the vLLM proposer;
- each draft length of a draft-model trace, from its accepted counts;
- the acceptance figures, each TTFT, TPOT and latency, each nearest-rank
  statistic and pass sum, each speedup and its parts, each model row and
  the summary, with exact fractions of its own.

Each section must equal its rebuild as canonical JSON, so 1, 1.0 and true
stay distinct. Besides the label and rule texts of the run, the verifier
uses one module of the run: the config parser checks the bounds.

The CPU cannot observe the run again. ``CANNOT_RECOMPUTE`` in the report
module names those fields: the raw times, the reference outputs, the
accepted counts of the draft model, the model digests, the reference lead,
the token checks, the environment, the load averages and the elapsed
times. The verifier checks their form and bounds only. It requires every
check count to be complete, every mismatch to be zero and the reference
lead to be above zero. The timed passes run inside the run, so their
times must sum to less than its elapsed time. A matching digest shows
internal consistency. It cannot prove that a timing was observed.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from hashlib import sha256

from .memory_access_benchmark import TIMER
from .memory_access_plan import canonical_json_bytes
from .memory_access_report import DIGEST_FIELD, report_digest
from .serve_load_bench import LOAD_RULE
from .spec_decode_config import SpecDecodeConfig, SpecDecodeError, parse_config
from .spec_decode_report import (
    INJECTED_RUNNER,
    MEASUREMENT_BOUNDARY,
    MEASUREMENT_LABEL,
    MEASUREMENT_SCOPE,
    MODEL_BOUNDARY,
    REAL_RUNNER,
    REPORT_KIND,
    REPORT_SCHEMA_VERSION,
    SYNTHETIC_BOUNDARY,
    SYNTHETIC_LABEL,
    SYNTHETIC_SCOPE,
    method,
    verification_scope,
)
from .spec_decode_stats import STATISTICS_RULE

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
    "models",
    "reference",
    "devices",
    "host_load",
    "checks",
    "sides",
    "speedups",
    "lookup_sources",
    "model",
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
_SIDE_FIELDS = {
    "side",
    "device",
    "drafter",
    "draft_tokens",
    "trace",
    "acceptance",
    "timed_passes",
    "ttft",
    "tpot",
    "e2e",
    "pass_decode",
    "pass_e2e",
    "totals",
    "passes",
}
_PASS_FIELDS = {"repeat", "position", "times", "load_before", "load_after"}
# The CPU side imports torch before any other device, so a skipped MPS side
# can only have one of the MPS reasons of serve_load_bench.device_status.
_SKIP_REASONS = ("pytorch_without_mps", "mps_unavailable")
_KINDS = ("repetitive", "distinct")
_TOKEN = re.compile(r"[A-Za-z0-9._+-]{1,64}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_NS = 10**9
_GRID = 1000


class SpecDecodeVerificationError(SpecDecodeError):
    """Raised when a report was read but fails verification."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpecDecodeVerificationError(message)


def _same(given: object, rebuilt: object, section: str) -> None:
    _require(
        canonical_json_bytes(given) == canonical_json_bytes(rebuilt),
        f"{section} does not match its rebuild",
    )


def _draw(seed: int, index: int, field: str, low: int, high: int) -> int:
    digest = sha256(f"{seed}:{index}:{field}".encode("ascii")).digest()
    return low + int.from_bytes(digest[:8], "big") % (high - low + 1)


def _distinct(seed: int, index: int, count: int, vocab: int) -> list[int]:
    free = list(range(vocab))
    return [
        free.pop(_draw(seed, index, f"token-{k}", 0, len(free) - 1))
        for k in range(count)
    ]


def _mix(config: SpecDecodeConfig) -> list[tuple[str, list[int], int]]:
    """Each request as (kind, prompt, output tokens)."""

    spec = config.requests
    vocab = config.target.vocab_size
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
        if index % 2:
            mix.append(("distinct", _distinct(spec.seed, index, length, vocab), output))
            continue
        unit = _draw(
            spec.seed,
            index,
            "unit_tokens",
            spec.min_unit_tokens,
            spec.max_unit_tokens,
        )
        pattern = _distinct(spec.seed, index, unit, vocab)
        mix.append(("repetitive", [pattern[k % unit] for k in range(length)], output))
    return mix


def _parameters(spec) -> int:
    width, expansion = spec.embedding_dim, spec.feed_forward_expansion
    embeddings = spec.vocab_size * width * 2 + spec.block_size * width
    block = 4 * width * width + 4 * width  # query, key, value, projection
    block += 2 * expansion * width * width + (expansion + 1) * width  # MLP
    block += 4 * width  # two layer norms
    return embeddings + spec.layer_count * block + 2 * width


def _ngram(
    context: list[int], low: int, high: int, k: int, limit: int
) -> tuple[int, list[int]]:
    """The longest earlier suffix match: try each length, then each start.

    Return the context index of the first draft token, or -1, and the drafts.
    """

    total = len(context)
    k = min(k, limit - total)
    if total < low or k <= 0:
        return -1, []
    for size in range(min(high, total - 1), low - 1, -1):
        suffix = context[total - size :]
        for start in range(total - size):
            if context[start : start + size] == suffix:
                follow = start + size
                return follow, context[follow : follow + min(k, total - follow)]
    return -1, []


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


def _float(numerator: int, denominator: int) -> float:
    return float(Fraction(numerator, denominator))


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


def _check_models(models: object, config: SpecDecodeConfig) -> None:
    _require(
        type(models) is dict and set(models) == {"target", "draft"},
        "models fields do not match the schema",
    )
    for name, spec in (("target", config.target), ("draft", config.draft)):
        item = models[name]
        _require(
            type(item) is dict
            and set(item) == {"parameter_count", "model_sha256", "dtype"}
            and type(item["model_sha256"]) is str
            and _SHA256.fullmatch(item["model_sha256"]) is not None,
            f"the {name} model fields do not match the schema",
        )
        _same(
            item,
            {
                "parameter_count": _parameters(spec),
                "model_sha256": item["model_sha256"],
                "dtype": "float32",
            },
            f"the {name} model",
        )


def _check_reference(reference: object, mix: list, vocab: int) -> list[list[int]]:
    _require(
        type(reference) is dict
        and set(reference) == {"outputs", "outputs_sha256", "min_lead"},
        "reference fields do not match the schema",
    )
    outputs = reference["outputs"]
    _require(
        type(outputs) is list
        and len(outputs) == len(mix)
        and all(
            type(output) is list
            and len(output) == length
            and all(type(token) is int and 0 <= token < vocab for token in output)
            for output, (_, _, length) in zip(outputs, mix)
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
    return outputs


def _check_devices(devices: object, config: SpecDecodeConfig) -> list[str]:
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


def _expected_trace(
    drafter: str, k: int, prompt: list[int], output: list[int], config, given
) -> tuple[list[int], list[int]]:
    """Rebuild one trace: plain and n-gram in full, draft lengths for a model."""

    drafted: list[int] = []
    accepted: list[int] = []
    emitted = 1
    window = config.ngram
    while emitted < len(output):
        width = min(k, len(output) - emitted - 1)
        if drafter == "none":
            drafts: list[int] = []
        elif drafter == "ngram":
            _, drafts = _ngram(
                prompt + output[:emitted],
                window.prompt_lookup_min,
                window.prompt_lookup_max,
                width,
                config.slot_tokens,
            )
        else:
            step = len(drafted)
            taken = given["accepted"]
            _require(
                step < len(taken)
                and type(taken[step]) is int
                and 0 <= taken[step] <= width,
                "a draft-model trace must accept 0 to d drafts in each step",
            )
            drafted.append(width)
            accepted.append(taken[step])
            emitted += taken[step] + 1
            continue
        count = 0
        while count < len(drafts) and drafts[count] == output[emitted + count]:
            count += 1
        drafted.append(len(drafts))
        accepted.append(count)
        emitted += count + 1
    return drafted, accepted


def _figures(pairs: list[tuple[int, int]], tokens: int, k: int) -> dict:
    steps = len(pairs)
    verify = sum(1 for drafted, _ in pairs if drafted > 0)
    drafted = sum(count for count, _ in pairs)
    accepted = sum(count for _, count in pairs)
    histogram = [0] * (k + 1)
    for count, taken in pairs:
        if count > 0:
            histogram[taken] += 1
    return {
        "steps": steps,
        "verify_steps": verify,
        "drafted_tokens": drafted,
        "accepted_tokens": accepted,
        "acceptance_rate": _float(accepted, drafted) if drafted else None,
        "accepted_per_verify_step": _float(accepted, verify) if verify else None,
        "mean_acceptance_length": (
            float(1 + Fraction(accepted, verify)) if verify else None
        ),
        "tokens_per_step": _float(tokens, steps),
        "lookup_hit_share": _float(verify, steps),
        "histogram": histogram,
    }


def _side(
    side: object,
    index: int,
    expected: tuple[str, str, int],
    config: SpecDecodeConfig,
    mix: list,
    outputs: list[list[int]],
    count: int,
) -> int:
    """Check one side against its rebuild; return the sum of its pass times."""

    device, drafter, k = expected
    name = f"{device}-plain" if drafter == "none" else f"{device}-{drafter}-k{k}"
    _require(
        type(side) is dict and set(side) == _SIDE_FIELDS,
        f"side {index} fields do not match the schema",
    )
    trace = side["trace"]
    _require(
        type(trace) is list
        and len(trace) == len(mix)
        and all(
            type(item) is dict
            and set(item) == {"drafted", "accepted"}
            and type(item["accepted"]) is list
            for item in trace
        ),
        f"{name}: one trace entry for each request",
    )
    rebuilt_trace = []
    pooled_pairs = {"all": [], **{kind: [] for kind in _KINDS}}
    tokens = {"all": 0, **{kind: 0 for kind in _KINDS}}
    for item, (kind, prompt, length), output in zip(trace, mix, outputs):
        drafted, accepted = _expected_trace(drafter, k, prompt, output, config, item)
        rebuilt_trace.append({"drafted": drafted, "accepted": accepted})
        pairs = list(zip(drafted, accepted))
        pooled_pairs["all"].extend(pairs)
        pooled_pairs[kind].extend(pairs)
        tokens["all"] += length - 1
        tokens[kind] += length - 1
    _same(trace, rebuilt_trace, f"the trace of {name}")
    passes = side["passes"]
    repeats = config.load.repeats
    _require(
        type(passes) is list and len(passes) == repeats,
        f"{name}: one pass for each repeat",
    )
    pooled = {"ttft": [], "tpot": [], "e2e": []}
    decode, e2e = [], []
    totals = {"ttft_ns": 0, "draft_ns": 0, "verify_ns": 0}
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
        times = item["times"]
        _require(
            type(times) is list
            and len(times) == len(mix)
            and all(
                type(triple) is list
                and len(triple) == 3
                and all(type(value) is int for value in triple)
                and triple[0] > 0
                and triple[2] > 0
                and (triple[1] == 0 if drafter == "none" else triple[1] >= 0)
                for triple in times
            ),
            f"{name}: pass {repeat} needs a positive TTFT and verify time for "
            "each request, and a draft time only with a drafter",
        )
        _floats(item["load_before"], f"{name} load_before")
        _floats(item["load_after"], f"{name} load_after")
        for (ttft, draft, verify), (_, _, length) in zip(times, mix):
            pooled["ttft"].append(ttft)
            pooled["tpot"].append((draft + verify) // (length - 1))
            pooled["e2e"].append(ttft + draft + verify)
            totals["ttft_ns"] += ttft
            totals["draft_ns"] += draft
            totals["verify_ns"] += verify
        decode.append(sum(draft + verify for _, draft, verify in times))
        e2e.append(sum(sum(triple) for triple in times))
    rebuilt = {
        "side": name,
        "device": device,
        "drafter": drafter,
        "draft_tokens": k,
        "trace": rebuilt_trace,
        "acceptance": {
            group: _figures(pairs, tokens[group], k)
            for group, pairs in pooled_pairs.items()
        },
        "timed_passes": repeats,
        "ttft": _summary(pooled["ttft"]),
        "tpot": _summary(pooled["tpot"]),
        "e2e": _summary(pooled["e2e"]),
        "pass_decode": _summary(decode),
        "pass_e2e": _summary(e2e),
        "totals": totals,
        "passes": passes,
    }
    _same(side, rebuilt, f"side {name}")
    return sum(totals.values())


def _lookup_rows(config: SpecDecodeConfig, mix: list, outputs: list) -> list[dict]:
    window = config.ngram
    rows = []
    for k in config.load.draft_tokens:
        counts = {
            kind: {
                source: {"verify_steps": 0, "drafted_tokens": 0, "accepted_tokens": 0}
                for source in ("prompt", "output")
            }
            for kind in _KINDS
        }
        for (kind, prompt, length), output in zip(mix, outputs):
            emitted = 1
            while emitted < length:
                follow, drafts = _ngram(
                    prompt + output[:emitted],
                    window.prompt_lookup_min,
                    window.prompt_lookup_max,
                    min(k, length - emitted - 1),
                    config.slot_tokens,
                )
                count = 0
                while count < len(drafts) and drafts[count] == output[emitted + count]:
                    count += 1
                if drafts:
                    cell = counts[kind]["prompt" if follow < len(prompt) else "output"]
                    cell["verify_steps"] += 1
                    cell["drafted_tokens"] += len(drafts)
                    cell["accepted_tokens"] += count
                emitted += count + 1
        rows.append({"draft_tokens": k, **counts})
    return rows


def _median(passes: list) -> dict:
    """The pass at nearest rank 50 by decode time; a tie takes the earlier repeat."""

    decode = [sum(t[1] + t[2] for t in item["times"]) for item in passes]
    order = sorted(range(len(passes)), key=lambda index: (decode[index], index))
    return passes[order[-(-len(order) // 2) - 1]]


def _costs(plain: dict, side: dict) -> tuple[Fraction, Fraction, Fraction, int]:
    """Draft and verify cost of a step, tokens per step, plain ns of one pass."""

    base, chosen = _median(plain["passes"]), _median(side["passes"])
    plain_ns = sum(t[1] + t[2] for t in base["times"])
    plain_steps = plain["acceptance"]["all"]["steps"]
    steps = side["acceptance"]["all"]["steps"]
    draft = Fraction(sum(t[1] for t in chosen["times"]) * plain_steps)
    verify = Fraction(sum(t[2] for t in chosen["times"]) * plain_steps)
    return (
        draft / (steps * plain_ns),
        verify / (steps * plain_ns),
        Fraction(plain_steps, steps),
        plain_ns,
    )


def _parts(plain: dict, side: dict) -> dict:
    draft, verify, tokens, plain_ns = _costs(plain, side)
    plain_steps = plain["acceptance"]["all"]["steps"]
    return {
        "side": side["side"],
        "plain_side": plain["side"],
        "plain_median_repeat": _median(plain["passes"])["repeat"],
        "median_repeat": _median(side["passes"])["repeat"],
        "plain_step_ns": _float(plain_ns, plain_steps),
        "tokens_per_step": float(tokens),
        "draft_cost": float(draft),
        "verify_cost": float(verify),
        "step_cost": float(draft + verify),
        "speedup": float(tokens / (draft + verify)),
        "e2e_speedup": _float(
            plain["pass_e2e"]["median_ns"], side["pass_e2e"]["median_ns"]
        ),
    }


def _iid(k: int, p: Fraction) -> Fraction:
    """Tokens of one step when each draft passes with probability p alone."""

    return 1 + sum((p**i for i in range(1, k + 1)), start=Fraction(0))


def _model_rows(sides: list[dict], parts: dict) -> list[dict]:
    plain = {side["device"]: side for side in sides if side["drafter"] == "none"}
    rows = []
    for side in sides:
        figures = side["acceptance"]["all"]
        drafted, accepted = figures["drafted_tokens"], figures["accepted_tokens"]
        if side["drafter"] != "draft-model" or drafted == 0:
            continue
        k = side["draft_tokens"]
        draft, verify, _, _ = _costs(plain[side["device"]], side)
        cost = draft * figures["steps"] / drafted
        step_cost = draft + verify
        expected = _iid(k, Fraction(accepted, drafted))
        reach = next(
            (
                i
                for i in range(1, _GRID + 1)
                if _iid(k, Fraction(i, _GRID)) >= step_cost
            ),
            None,
        )
        rows.append(
            {
                "side": side["side"],
                "draft_tokens": k,
                "acceptance_rate": figures["acceptance_rate"],
                "iid_tokens_per_step": float(expected),
                "measured_tokens_per_step": figures["tokens_per_step"],
                "draft_cost_per_token": float(cost),
                "textbook_speedup": float(expected / (1 + k * cost)),
                "measured_step_cost": parts[side["side"]]["step_cost"],
                "measured_speedup": parts[side["side"]]["speedup"],
                "break_even_acceptance": None if reach is None else reach / _GRID,
            }
        )
    return rows


def _summary_section(report: dict, measured: bool, parts: dict) -> dict:
    rows = []
    for side in report["sides"]:
        figures = side["acceptance"]["all"]
        rows.append(
            {
                "side": side["side"],
                "device": side["device"],
                "drafter": side["drafter"],
                "draft_tokens": side["draft_tokens"],
                "acceptance_rate": figures["acceptance_rate"],
                "mean_acceptance_length": figures["mean_acceptance_length"],
                "ttft_median_ns": side["ttft"]["median_ns"],
                "tpot_median_ns": side["tpot"]["median_ns"],
                "tpot_p90_ns": side["tpot"]["p90_ns"],
                "e2e_median_ns": side["e2e"]["median_ns"],
                "e2e_p90_ns": side["e2e"]["p90_ns"],
                "speedup": (
                    parts[side["side"]]["speedup"] if side["side"] in parts else None
                ),
                "load_average_first_pass": side["passes"][0]["load_before"],
                "load_average_last_pass": side["passes"][-1]["load_after"],
            }
        )
    checks = report["checks"]
    return {
        "label": report["label"],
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
    report: object, *, config: SpecDecodeConfig | None = None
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
    except SpecDecodeError as error:
        raise SpecDecodeVerificationError(f"the report config: {error}") from error
    _same(report["config"], parsed.to_mapping(), "config")
    _require(
        report["config_sha256"] == parsed.fingerprint(),
        "the config digest does not match the config",
    )
    if config is not None:
        _require(
            isinstance(config, SpecDecodeConfig)
            and config.fingerprint() == parsed.fingerprint(),
            "the report comes from another config",
        )
    _require(
        report["percentile_method"] == STATISTICS_RULE,
        "the percentile method is not the rule of this lab",
    )
    _same(report["method"], method(), "method")
    _check_environment(report["environment"])
    mix = _mix(parsed)
    entries = [
        {
            "request_id": f"r{index:03d}",
            "kind": kind,
            "prompt": prompt,
            "output_tokens": output,
        }
        for index, (kind, prompt, output) in enumerate(mix)
    ]
    _same(
        report["mix"],
        {
            "requests": len(mix),
            "mix_sha256": sha256(canonical_json_bytes(entries)).hexdigest(),
            "prompt_tokens": sum(len(prompt) for _, prompt, _ in mix),
            "output_tokens": sum(output for _, _, output in mix),
            "kinds": {kind: sum(item[0] == kind for item in mix) for kind in _KINDS},
        },
        "mix",
    )
    _check_models(report["models"], parsed)
    outputs = _check_reference(report["reference"], mix, parsed.target.vocab_size)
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
    plan = parsed.load
    expected = []
    for device in run_devices:
        expected.append((device, "none", 0))
        expected.extend((device, "draft-model", k) for k in plan.draft_tokens)
        expected.extend((device, "ngram", k) for k in plan.draft_tokens)
    _same(
        report["checks"],
        {
            "warmup_passes": plan.warmup * len(expected),
            "timed_passes": plan.repeats * len(expected),
            "checked_passes": (plan.warmup + plan.repeats) * len(expected),
            "mismatched_passes": 0,
        },
        "checks",
    )
    sides = report["sides"]
    _require(
        type(sides) is list and len(sides) == len(expected),
        "one side for each run device, drafter and draft length",
    )
    timed = sum(
        _side(side, index, item, parsed, mix, outputs, len(expected))
        for index, (side, item) in enumerate(zip(sides, expected))
    )
    plain = {side["device"]: side for side in sides if side["drafter"] == "none"}
    rebuilt_parts = [
        _parts(plain[side["device"]], side)
        for side in sides
        if side["drafter"] != "none"
    ]
    _same(report["speedups"], rebuilt_parts, "speedups")
    _same(
        report["lookup_sources"],
        _lookup_rows(parsed, mix, outputs),
        "lookup_sources",
    )
    parts = {row["side"]: row for row in rebuilt_parts}
    model = report["model"]
    _require(
        type(model) is dict
        and set(model) == {"boundary", "rows"}
        and model["boundary"] == MODEL_BOUNDARY,
        "model fields do not match the schema",
    )
    _same(model["rows"], _model_rows(sides, parts), "model rows")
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
    _same(report["summary"], _summary_section(report, measured, parts), "summary")
    return {
        **report["summary"],
        "report_sha256": report[DIGEST_FIELD],
        "scope": report["measurement_scope"],
    }
