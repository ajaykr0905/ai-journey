"""Verify a tail latency report with code of its own.

The verifier does not call the builder. It checks the exact fields and the
seal, binds the embedded config to ``--config`` when one is given, checks
the source file SHA-256 and the Day 87 seal of the source, and then
recomputes every number:

- the request samples from the Day 87 verifier's own mix and schedule code,
  not from ``serve_load_mix`` and ``serve_load_stats``;
- each nearest-rank index with integer arithmetic on the decimal string;
- each interval from integer binomial weights over ``b**n``;
- each plan count by direct comparison of integer powers.

Last, it compares the canonical bytes of the rebuilt report with the given
report. Nothing here imports torch.
"""

from __future__ import annotations

import json
from hashlib import sha256
from math import comb

from .latency_tails_config import LatencyTailsConfig, parse_config
from .latency_tails_interval import INTERVAL_RULE
from .latency_tails_plan import PLAN_RULE
from .latency_tails_quantiles import LINEAR_RULE, NEAREST_RANK_RULE, LatencyTailsError
from .latency_tails_report import EVIDENCE_BOUNDARY, KIND, SEGMENT_RULE
from .serve_load_config import ServeLoadError
from .serve_load_config import parse_config as parse_serve_load
from .serve_load_verify import ServeLoadVerificationError, _mix, _schedule
from .serve_load_verify import verify_report as verify_serve_load

FIELDS = {
    "schema_version",
    "kind",
    "config",
    "config_sha256",
    "source",
    "rules",
    "sides",
    "plan",
    "evidence_boundary",
    "report_sha256",
}


class LatencyTailsVerificationError(LatencyTailsError):
    """A report does not match what its config and source give."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LatencyTailsVerificationError(message)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _ratio(text: str) -> tuple[int, int]:
    """A decimal string as an integer numerator and a power-of-ten denominator."""

    whole, _, part = text.partition(".")
    scale = 10 ** len(part)
    return int(whole) * scale + int(part or "0"), scale


def _index(count: int, percentile: str) -> int:
    top, scale = _ratio(percentile)
    return -(-top * count // (100 * scale)) - 1


def _ranks(count: int, percentile: str, level: str) -> tuple[int, int, int, int] | None:
    """Lower and upper ranks with the coverage as numerator over denominator."""

    top, scale = _ratio(percentile)
    a, b = top, 100 * scale
    weights = [comb(count, k) * a**k * (b - a) ** (count - k) for k in range(count + 1)]
    total = b**count
    lv, ls = _ratio(level)
    # A tail probability w / total is at most (1 - level) / 2 when
    # 2 * w * ls <= (ls - lv) * total.
    cumulative, below = 0, []
    for weight in weights:
        cumulative += weight
        below.append(cumulative)
    lower = 0
    for rank in range(1, count + 1):
        if 2 * below[rank - 1] * ls <= (ls - lv) * total:
            lower = rank
    upper = count + 1
    for rank in range(count, 0, -1):
        if 2 * (total - below[rank - 1]) * ls <= (ls - lv) * total:
            upper = rank
    if lower < 1 or upper > count:
        return None
    return lower, upper, below[upper - 1] - below[lower - 1], total


def _decimal(numerator: int, denominator: int) -> str:
    scaled = (numerator * 10**6 * 2 + denominator) // (2 * denominator)
    return f"{scaled // 10**6}.{scaled % 10**6:06d}"


def _linear(ordered: list[int], percentile: str) -> str:
    """Linear interpolation in thousandths of a nanosecond, rounded half up."""

    top, scale = _ratio(percentile)
    # position = (n - 1) * top / (100 * scale) = whole + rest / denominator
    denominator = 100 * scale
    whole, rest = divmod((len(ordered) - 1) * top, denominator)
    low = ordered[whole]
    gap = ordered[whole + 1] - low if whole + 1 < len(ordered) else 0
    milli = (2000 * (low * denominator + rest * gap) + denominator) // (2 * denominator)
    return f"{milli // 1000}.{milli % 1000:03d}"


def _plan_count(percentile: str, level: str) -> int:
    top, scale = _ratio(percentile)
    a, b = top, 100 * scale
    lv, ls = _ratio(level)
    count, high, low, whole = 1, a, b - a, b
    while 2 * high * ls > (ls - lv) * whole or 2 * low * ls > (ls - lv) * whole:
        count, high, low, whole = count + 1, high * a, low * (b - a), whole * b
    return count


def _below_maximum(percentile: str) -> int:
    count = 1
    while _index(count, percentile) == count - 1:
        count += 1
    return count


def _samples(source: dict) -> dict[str, dict[str, list[int]]]:
    try:
        config = parse_serve_load(source["config"])
        verify_serve_load(source, config=config)
    except (KeyError, ServeLoadError, ServeLoadVerificationError) as error:
        raise LatencyTailsVerificationError(
            f"the source failed the Day 87 check: {error}"
        )
    mix = _mix(config)
    outputs = [output for _, output in mix]
    result = {}
    for side in source["sides"]:
        admitted, completed = _schedule(outputs, side["batch_size"])
        pooled = {"ttft_ns": [], "tpot_ns": [], "e2e_ns": [], "prompt_tokens": []}
        for timed in side["passes"]:
            ends, total = [], 0
            for tick in timed["tick_ns"]:
                total += tick
                ends.append(total)
            for first, last, output in zip(admitted, completed, outputs):
                send = ends[first - 1] if first else 0
                pooled["ttft_ns"].append(ends[first] - send)
                pooled["tpot_ns"].append((ends[last] - ends[first]) // (output - 1))
                pooled["e2e_ns"].append(ends[last] - send)
            pooled["prompt_tokens"].extend(len(prompt) for prompt, _ in mix)
        result[side["side"]] = pooled
    return result


def _rows(values: list[int], config: LatencyTailsConfig) -> dict[str, object]:
    ordered, count = sorted(values), len(values)
    rows = []
    for percentile in config.percentiles:
        index = _index(count, percentile)
        ranks = _ranks(count, percentile, config.level)
        rows.append(
            {
                "percentile": percentile,
                "value_ns": ordered[index],
                "linear_ns": _linear(ordered, percentile),
                "is_maximum": index == count - 1,
                "interval_ns": None
                if ranks is None
                else [ordered[ranks[0] - 1], ordered[ranks[1] - 1]],
                "coverage": None if ranks is None else _decimal(ranks[2], ranks[3]),
            }
        )
    return {"count": count, "max_ns": ordered[-1], "percentiles": rows}


def _goodput(
    pooled: dict[str, list[int]], config: LatencyTailsConfig
) -> dict[str, object]:
    met = 0
    for index in range(len(pooled["ttft_ns"])):
        if (
            pooled["ttft_ns"][index] <= config.slo_ttft_ns
            and pooled["tpot_ns"][index] <= config.slo_tpot_ns
        ):
            met += 1
    total = len(pooled["ttft_ns"])
    return {"met": met, "requests": total, "fraction": _decimal(met, total)}


def _segments(pooled: dict[str, list[int]]) -> dict[str, object]:
    lengths = pooled["prompt_tokens"]
    split = sorted(lengths)[_index(len(lengths), "50")]
    result: dict[str, object] = {"split_tokens": split}
    for name, short in (("short", True), ("long", False)):
        values = sorted(
            t for t, n in zip(pooled["ttft_ns"], lengths) if (n <= split) == short
        )
        result[name] = {
            "count": len(values),
            "ttft_p50_ns": values[_index(len(values), "50")],
            "ttft_p90_ns": values[_index(len(values), "90")],
        }
    return result


def verify_report(
    report: object, source_payload: bytes, *, config: LatencyTailsConfig | None = None
) -> dict[str, object]:
    """Rebuild the report from its config and source, and compare the bytes."""

    _require(type(report) is dict, "a report must be a JSON object")
    _require(
        set(report) == FIELDS, f"report fields mismatch: {sorted(set(report) ^ FIELDS)}"
    )
    _require(
        report["schema_version"] == 1 and report["kind"] == KIND,
        "not a latency tails report",
    )
    unsigned = {key: value for key, value in report.items() if key != "report_sha256"}
    _require(
        report["report_sha256"] == sha256(_canonical(unsigned)).hexdigest(),
        "the report seal does not match its content",
    )
    embedded = parse_config(report["config"])
    if config is not None:
        _require(
            config.to_mapping() == embedded.to_mapping(),
            "the report binds another config",
        )
    _require(
        report["config_sha256"] == embedded.config_sha256,
        "config_sha256 does not match the config",
    )
    _require(
        sha256(source_payload).hexdigest() == embedded.source_sha256,
        "the source file does not match the config SHA-256",
    )
    try:
        source = json.loads(source_payload)
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise LatencyTailsVerificationError("the source is not JSON") from error
    _require(
        type(source) is dict and source.get("kind") == "serve_load_test",
        "the source is not a Day 87 report",
    )
    pooled = _samples(source)
    requests = source["mix"]["requests"]
    rebuilt = {
        "schema_version": 1,
        "kind": KIND,
        "config": embedded.to_mapping(),
        "config_sha256": embedded.config_sha256,
        "source": {
            "path": embedded.source_path,
            "file_sha256": embedded.source_sha256,
            "report_sha256": source["report_sha256"],
            "kind": source["kind"],
            "requests_per_pass": requests,
        },
        "rules": {
            "percentile": NEAREST_RANK_RULE,
            "linear": LINEAR_RULE,
            "segment": SEGMENT_RULE,
            "interval": INTERVAL_RULE,
            "plan": PLAN_RULE,
        },
        "sides": [
            {
                "side": side["side"],
                "device": side["device"],
                "batch_size": side["batch_size"],
                "metrics": {
                    name: _rows(pooled[side["side"]][name], embedded)
                    for name in embedded.metrics
                },
                "goodput": _goodput(pooled[side["side"]], embedded),
                "segments": _segments(pooled[side["side"]]),
            }
            for side in source["sides"]
        ],
        "plan": [
            {
                "percentile": percentile,
                "level": level,
                "below_maximum": _below_maximum(percentile),
                "with_interval": (needed := _plan_count(percentile, level)),
                "passes": -(-needed // requests),
            }
            for percentile in embedded.plan_percentiles
            for level in embedded.plan_levels
        ],
        "evidence_boundary": EVIDENCE_BOUNDARY,
    }
    rebuilt["report_sha256"] = sha256(_canonical(rebuilt)).hexdigest()
    _require(
        _canonical(rebuilt) == _canonical(report),
        "the report does not match its rebuild",
    )
    tails = [
        row
        for side in rebuilt["sides"]
        for metric in side["metrics"].values()
        for row in metric["percentiles"]
    ]
    return {
        "report_sha256": report["report_sha256"],
        "sides": len(rebuilt["sides"]),
        "tails": len(tails),
        "maximum": sum(row["is_maximum"] for row in tails),
        "no_interval": sum(row["interval_ns"] is None for row in tails),
    }
