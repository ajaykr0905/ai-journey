"""Independent verification of sealed Day 83 reports, on the CPU alone.

The verifier never imports torch and never starts a rank. It rebuilds each
fact that the config and the raw samples fix, with its own code:

- the seal, the config digest, the sweep sizes and the gloo ring segments;
- the digest of the exact expected sum of each size and world, from the
  declared input rule;
- the maximum over the ranks of each iteration, the nearest-rank
  statistics, each rank median, each algbw and busbw and their ranges;
- the fit of each world with the Day 75 verifier's own closed form, each
  residual, each ring quantity, the ring predictions and their agreement;
- the summary.

Each section must equal its rebuild as canonical JSON, so 1, 1.0 and true
stay distinct. Besides the label and rule texts of the run, the verifier
uses one module of the run: the config parser checks the bounds.

The CPU cannot observe the run again. ``CANNOT_RECOMPUTE`` in the report
module names those fields: the raw samples, the output digests, the check
counts, the start times, the log sizes, the gloo settings, the environment
and the load averages. The verifier checks their form and bounds only, and
it requires every check count to be complete and every mismatch to be zero.
The bounds follow the clocks of the run. Each rank joins its group and
times its iterations inside its own process, which the launcher's clock of
the world contains, so the start time and the timed samples of each rank
must sum to less than the elapsed time of its world. The worlds run one
after another inside the run, and the run stays inside its budget. A log
size must fit the signed 64-bit file size that ``os.stat`` gives.
A matching digest shows internal consistency. It cannot prove that a
timing was observed or that the ranks ran.
"""

from __future__ import annotations

import json
import math
import re
from hashlib import sha256

import numpy

from .gloo_config import (
    BACKEND,
    INPUT_RULE,
    GlooAllreduceError,
    GlooConfig,
    parse_config,
)
from .gloo_fit import (
    CAN_SAY,
    CANNOT_SAY,
    FIT_METHOD,
    PREDICTION_RULE,
    RESIDUAL_RULE,
    RING_FORMULA,
)
from .gloo_launch import LOOPBACK_NAMES, REMOVED_VARIABLES, THREAD_VARIABLES
from .gloo_report import (
    CHECK_RULE,
    INJECTED_RUNNER,
    LOAD_SOURCE,
    MEASUREMENT_BOUNDARY,
    MEASUREMENT_LABEL,
    MEASUREMENT_SCOPE,
    REAL_RUNNER,
    REPORT_DIGEST_FIELD,
    REPORT_KIND,
    SEGMENT_RULE,
    SYNTHETIC_BOUNDARY,
    SYNTHETIC_LABEL,
    SYNTHETIC_SCOPE,
    TIMING_RULE,
    verification_scope,
)
from .gloo_stats import MAXIMUM_RULE, RATE_RULE
from .gloo_worker import TIMER
from .gpu_timing_verify import GpuTimingVerificationError
from .gpu_timing_verify import _fit as _closed_form_fit
from .memory_access_benchmark import PERCENTILE_METHOD

_NS = 1_000_000_000
_FLOAT_BYTES = 4
# os.stat gives a file size as a signed 64-bit off_t.
_FILE_BYTES_LIMIT = 1 << 63
_INTERFACE = "GLOO_SOCKET_IFNAME"
_CHUNK = 1 << 20
_TOKEN = re.compile(r"[A-Za-z0-9._+-]{1,64}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FIELDS = {
    "schema_version",
    "kind",
    "measured",
    "measurement_scope",
    "label",
    "evidence_boundary",
    "backend",
    "runner",
    "timer",
    "percentile_method",
    "config",
    "config_sha256",
    "environment",
    "method",
    "host_load",
    "worlds",
    "fit",
    "ring",
    "verification",
    "run",
    "summary",
    REPORT_DIGEST_FIELD,
}
_WORLD_FIELDS = {
    "world_size",
    "gloo_settings",
    "host_load",
    "elapsed_ns",
    "ranks",
    "sizes",
    "fit",
}
_SIZE_FIELDS = {
    "bytes",
    "elements",
    "gloo_ring_model",
    "rank_samples_ns",
    "iteration_max_ns",
    "timing",
    "rank_median_ns",
    "algbw_gb_per_second",
    "busbw_gb_per_second",
    "algbw_range_gb_per_second",
    "busbw_range_gb_per_second",
    "correctness",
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


class GlooVerificationError(GlooAllreduceError):
    """Raised when a sealed report does not survive independent recomputation."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GlooVerificationError(message)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _same(actual: object, expected: object, label: str) -> None:
    _require(_canonical(actual) == _canonical(expected), f"{label} does not match")


def _positive(value: object) -> bool:
    return type(value) is int and value > 0


def _triple(values: object) -> bool:
    return (
        type(values) is list
        and len(values) == 3
        and all(
            type(value) is float and math.isfinite(value) and value >= 0.0
            for value in values
        )
    )


def _seal(report: dict[str, object]) -> str:
    unsigned = {
        key: value for key, value in report.items() if key != REPORT_DIGEST_FIELD
    }
    try:
        return sha256(_canonical(unsigned)).hexdigest()
    except (TypeError, ValueError) as error:
        raise GlooVerificationError("the report is not finite JSON") from error


def _config(report: dict[str, object], given: GlooConfig | None) -> GlooConfig:
    try:
        config = parse_config(report["config"])
    except GlooAllreduceError as error:
        raise GlooVerificationError(
            f"the embedded config is invalid: {error}"
        ) from error
    _same(report["config"], config.to_mapping(), "the embedded config")
    _require(
        report["config_sha256"] == sha256(_canonical(report["config"])).hexdigest(),
        "config_sha256 does not match the embedded config",
    )
    if given is not None:
        _require(
            _canonical(given.to_mapping()) == _canonical(report["config"]),
            "the report does not come from the given config",
        )
    return config


def _sizes(config: GlooConfig) -> list[int]:
    plan = config.benchmark
    sizes = [plan.min_bytes]
    while sizes[-1] < plan.max_bytes:
        sizes.append(sizes[-1] * plan.step_factor)
    return sizes


def _segments(nbytes: int, world_size: int, limit: int) -> dict[str, int]:
    unit = _FLOAT_BYTES * max(1, limit // _FLOAT_BYTES)
    count = max((nbytes + unit - 1) // unit, 2 * world_size)
    count = (count + world_size - 1) // world_size * world_size
    each = (nbytes + count - 1) // count
    return {
        "segments": count,
        "segment_bytes": (each + _FLOAT_BYTES - 1) // _FLOAT_BYTES * _FLOAT_BYTES,
    }


def _expected_digest(world_size: int, elements: int, period: int) -> str:
    total = world_size * (world_size + 1) // 2
    digest = sha256()
    for start in range(0, elements, _CHUNK):
        stop = min(elements, start + _CHUNK)
        values = numpy.arange(start, stop, dtype=numpy.int64)
        values = (numpy.mod(values, period) + 1) * total
        digest.update(values.astype(numpy.dtype("<f4")).tobytes())
    return digest.hexdigest()


def _quartiles(samples: list[int]) -> dict[str, int]:
    ordered = sorted(samples)

    def rank(percentile: int) -> int:
        return ordered[-(-percentile * len(ordered) // 100) - 1]

    return {
        "count": len(ordered),
        "min_ns": ordered[0],
        "p25_ns": rank(25),
        "median_ns": rank(50),
        "p75_ns": rank(75),
        "max_ns": ordered[-1],
        "iqr_ns": rank(75) - rank(25),
    }


def _bus(world_size: int, nbytes: int, elapsed: int) -> float:
    return 2 * (world_size - 1) * nbytes / (world_size * elapsed)


def _size(
    entry: object, nbytes: int, world_size: int, config: GlooConfig, label: str
) -> dict[str, object]:
    _require(
        type(entry) is dict and set(entry) == _SIZE_FIELDS,
        f"{label}: fields do not match the schema",
    )
    iterations = config.benchmark.iterations
    samples = entry["rank_samples_ns"]
    _require(
        type(samples) is list
        and len(samples) == world_size
        and all(
            type(row) is list
            and len(row) == iterations
            and all(_positive(value) for value in row)
            for row in samples
        ),
        f"{label}: rank_samples_ns must hold {iterations} positive integers "
        "for each rank",
    )
    maxima = [max(row[index] for row in samples) for index in range(iterations)]
    timing = _quartiles(maxima)
    median = timing["median_ns"]
    expected = _expected_digest(
        world_size, nbytes // _FLOAT_BYTES, config.benchmark.input_period
    )
    rebuilt = {
        "bytes": nbytes,
        "elements": nbytes // _FLOAT_BYTES,
        "gloo_ring_model": _segments(nbytes, world_size, config.max_segment_bytes),
        "rank_samples_ns": samples,
        "iteration_max_ns": maxima,
        "timing": timing,
        "rank_median_ns": [_quartiles(row)["median_ns"] for row in samples],
        "algbw_gb_per_second": nbytes / median,
        "busbw_gb_per_second": _bus(world_size, nbytes, median),
        "algbw_range_gb_per_second": [
            nbytes / timing["p75_ns"],
            nbytes / timing["p25_ns"],
        ],
        "busbw_range_gb_per_second": [
            _bus(world_size, nbytes, timing["p75_ns"]),
            _bus(world_size, nbytes, timing["p25_ns"]),
        ],
        "correctness": {
            "expected_sha256": expected,
            "output_sha256": [expected] * world_size,
            "checked_results": world_size
            * (config.benchmark.warmup + config.benchmark.iterations),
            "mismatched_results": 0,
            "mismatched_elements": 0,
        },
    }
    for key, value in rebuilt.items():
        _same(entry[key], value, f"{label} {key}")
    return rebuilt


def _fit(world_size: int, sizes: list[int], medians: list[int]) -> dict[str, object]:
    try:
        a, b, worst = _closed_form_fit(sizes, medians)
    except GpuTimingVerificationError as error:
        raise GlooVerificationError(str(error)) from error
    rising = b > 0.0
    return {
        "intercept_ns": a,
        "slope_ns_per_byte": b,
        "points": len(sizes),
        "max_relative_residual": worst,
        "residuals": [(y - (a + b * x)) / y for x, y in zip(sizes, medians)],
        "crossover_bytes": a / b if a > 0.0 and rising else None,
        "asymptotic_algbw_gb_per_second": 1.0 / b if rising else None,
        "ring_alpha_ns": a / (2 * (world_size - 1)),
        "ring_link_gb_per_second": (
            2 * (world_size - 1) / (world_size * b) if rising else None
        ),
    }


def _settings(entry: object, threads: int, label: str) -> None:
    _require(type(entry) is dict, f"{label}: gloo_settings must be an object")
    interface = entry.get("interface")
    _require(interface in LOOPBACK_NAMES, f"{label}: the interface must be loopback")
    _same(
        entry,
        {
            "interface": interface,
            "variables": {
                _INTERFACE: interface,
                **{name: str(threads) for name in THREAD_VARIABLES},
            },
            "removed": list(REMOVED_VARIABLES),
        },
        f"{label} gloo_settings",
    )


def _world(
    entry: object, world_size: int, config: GlooConfig, max_ns: int
) -> dict[str, object]:
    label = f"world {world_size}"
    _require(
        type(entry) is dict and set(entry) == _WORLD_FIELDS,
        f"{label}: fields do not match the schema",
    )
    _require(entry["world_size"] == world_size, f"{label}: wrong world size")
    _settings(entry["gloo_settings"], config.launch.threads_per_rank, label)
    load = entry["host_load"]
    _require(
        type(load) is dict
        and set(load) == {"before", "after"}
        and _triple(load["before"])
        and _triple(load["after"]),
        f"{label}: host_load must hold two triples of load averages",
    )
    _require(
        _positive(entry["elapsed_ns"]) and entry["elapsed_ns"] <= max_ns,
        f"{label}: elapsed_ns must be positive and within the run budget",
    )
    ranks = entry["ranks"]
    _require(
        type(ranks) is list
        and len(ranks) == world_size
        and all(
            type(rank) is dict
            and set(rank) == {"rank", "torch_threads", "init_ns", "log_bytes"}
            and rank["rank"] == index
            and type(rank["rank"]) is int
            and rank["torch_threads"] == config.launch.threads_per_rank
            and type(rank["torch_threads"]) is int
            and _positive(rank["init_ns"])
            and type(rank["log_bytes"]) is int
            and 0 <= rank["log_bytes"] < _FILE_BYTES_LIMIT
            for index, rank in enumerate(ranks)
        ),
        f"{label}: ranks must list each rank with its threads and start time",
    )
    sizes = _sizes(config)
    entries = entry["sizes"]
    _require(
        type(entries) is list and len(entries) == len(sizes),
        f"{label}: one record for each size of the sweep",
    )
    rebuilt = [
        _size(item, nbytes, world_size, config, f"{label}, {nbytes} bytes")
        for item, nbytes in zip(entries, sizes)
    ]
    for index, rank in enumerate(ranks):
        busy = rank["init_ns"] + sum(
            sum(item["rank_samples_ns"][index]) for item in rebuilt
        )
        _require(
            busy < entry["elapsed_ns"],
            f"{label}: the start time and the timed samples of rank {index} "
            "sum to more than the elapsed time of its world",
        )
    medians = [item["timing"]["median_ns"] for item in rebuilt]
    fit = _fit(world_size, sizes, medians)
    _same(entry["fit"], fit, f"{label} fit")
    return {"world_size": world_size, "sizes": sizes, "medians": medians, "fit": fit}


def _ring(worlds: list[dict], config: GlooConfig) -> dict[str, object]:
    reference = config.ring_check.reference_world_size
    tolerance = config.ring_check.tolerance
    base = next(world["fit"] for world in worlds if world["world_size"] == reference)
    alpha, link = base["ring_alpha_ns"], base["ring_link_gb_per_second"]
    rows = []
    for world in worlds:
        n, fit = world["world_size"], world["fit"]
        own = fit["ring_link_gb_per_second"]
        row: dict[str, object] = {
            "world_size": n,
            "reference": n == reference,
            "ring_alpha_ns": fit["ring_alpha_ns"],
            "ring_link_gb_per_second": own,
            "alpha_ratio": fit["ring_alpha_ns"] / alpha if alpha > 0.0 else None,
            "link_ratio": own / link if link is not None and own is not None else None,
        }
        if link is None:
            row.update(predicted_ns=None, errors=None, max_abs_error=None, agrees=None)
        else:
            predicted = [
                2 * (n - 1) * alpha + 2 * (n - 1) * size / (n * link)
                for size in world["sizes"]
            ]
            errors = [(p - m) / m for p, m in zip(predicted, world["medians"])]
            worst = max(abs(value) for value in errors)
            row.update(
                predicted_ns=predicted,
                errors=errors,
                max_abs_error=worst,
                agrees=worst <= tolerance,
            )
        rows.append(row)
    return {
        "formula": RING_FORMULA,
        "prediction_rule": PREDICTION_RULE,
        "reference_world_size": reference,
        "tolerance": tolerance,
        "worlds": rows,
    }


def _summary(report: dict[str, object], label: str) -> dict[str, object]:
    rows = []
    for world, agreement in zip(report["worlds"], report["ring"]["worlds"]):
        sizes = world["sizes"]
        peak = sizes[0]
        for size in sizes[1:]:
            if size["busbw_gb_per_second"] > peak["busbw_gb_per_second"]:
                peak = size
        fit = world["fit"]
        rows.append(
            {
                "world_size": world["world_size"],
                "smallest_median_ns": sizes[0]["timing"]["median_ns"],
                "largest_median_ns": sizes[-1]["timing"]["median_ns"],
                "largest_busbw_gb_per_second": sizes[-1]["busbw_gb_per_second"],
                "peak_busbw_gb_per_second": peak["busbw_gb_per_second"],
                "peak_busbw_bytes": peak["bytes"],
                "intercept_ns": fit["intercept_ns"],
                "slope_ns_per_byte": fit["slope_ns_per_byte"],
                "max_relative_residual": fit["max_relative_residual"],
                "ring_alpha_ns": fit["ring_alpha_ns"],
                "ring_link_gb_per_second": fit["ring_link_gb_per_second"],
                "ring_max_abs_error": agreement["max_abs_error"],
                "ring_agrees": agreement["agrees"],
                "load_average_before": world["host_load"]["before"],
                "load_average_after": world["host_load"]["after"],
            }
        )
    worlds = report["worlds"]
    return {
        "label": label,
        "world_sizes": [world["world_size"] for world in worlds],
        "sizes": len(worlds[0]["sizes"]),
        "timed_samples": sum(
            len(row)
            for world in worlds
            for size in world["sizes"]
            for row in size["rank_samples_ns"]
        ),
        "checked_results": sum(
            size["correctness"]["checked_results"]
            for world in worlds
            for size in world["sizes"]
        ),
        "mismatched_results": 0,
        "worlds": rows,
        "load_average_before": report["host_load"]["before"],
        "load_average_after": report["host_load"]["after"],
    }


def _labels(report: dict[str, object]) -> str:
    measured = report["measured"]
    _require(type(measured) is bool, "measured must be a boolean")
    expected = (
        (MEASUREMENT_SCOPE, MEASUREMENT_LABEL, MEASUREMENT_BOUNDARY, REAL_RUNNER)
        if measured
        else (SYNTHETIC_SCOPE, SYNTHETIC_LABEL, SYNTHETIC_BOUNDARY, INJECTED_RUNNER)
    )
    _same(
        [
            report["measurement_scope"],
            report["label"],
            report["evidence_boundary"],
            report["runner"],
        ],
        list(expected),
        "the scope, label, boundary and runner of a "
        + ("measurement" if measured else "synthetic report"),
    )
    return expected[1]


def _environment(entry: object) -> None:
    _require(
        type(entry) is dict and set(entry) == _ENVIRONMENT_FIELDS,
        "environment fields do not match the schema",
    )
    for key in _ENVIRONMENT_FIELDS - {"cpu_count"}:
        _require(
            type(entry[key]) is str and _TOKEN.fullmatch(entry[key]) is not None,
            f"environment {key} must be a short token",
        )
    count = entry["cpu_count"]
    _require(count is None or _positive(count), "cpu_count must be positive or null")


def verify_report(
    report: object, *, config: GlooConfig | None = None
) -> dict[str, object]:
    """Recompute a sealed report on the CPU; return its digest and summary."""

    _require(type(report) is dict, "a report must be a JSON object")
    _require(set(report) == _FIELDS, "report fields do not match the schema")
    _require(
        type(report[REPORT_DIGEST_FIELD]) is str
        and _SHA256.fullmatch(report[REPORT_DIGEST_FIELD]) is not None
        and report[REPORT_DIGEST_FIELD] == _seal(report),
        "the report digest does not match its content",
    )
    _require(
        report["schema_version"] == 1 and type(report["schema_version"]) is int,
        "unsupported report schema_version",
    )
    _require(report["kind"] == REPORT_KIND, f"kind must be {REPORT_KIND}")
    label = _labels(report)
    _same(
        [report["backend"], report["timer"], report["percentile_method"]],
        [BACKEND, TIMER, PERCENTILE_METHOD],
        "the backend, timer and percentile method",
    )
    parsed = _config(report, config)
    _environment(report["environment"])
    _same(
        report["method"],
        {
            "timing": TIMING_RULE,
            "maximum": MAXIMUM_RULE,
            "rates": RATE_RULE,
            "input": INPUT_RULE,
            "check": CHECK_RULE,
            "segments": SEGMENT_RULE,
        },
        "the method texts",
    )
    load = report["host_load"]
    _require(
        type(load) is dict
        and set(load) == {"source", "before", "after"}
        and load["source"] == LOAD_SOURCE
        and _triple(load["before"])
        and _triple(load["after"]),
        "host_load must hold the source and two triples of load averages",
    )
    max_ns = parsed.benchmark.max_runtime_seconds * _NS
    run = report["run"]
    _require(
        type(run) is dict
        and set(run) == {"max_runtime_ns", "elapsed_ns"}
        and run["max_runtime_ns"] == max_ns
        and type(run["max_runtime_ns"]) is int
        and _positive(run["elapsed_ns"])
        and run["elapsed_ns"] <= max_ns,
        "run must hold the budget and an elapsed time within it",
    )
    worlds = report["worlds"]
    sizes = parsed.launch.world_sizes
    _require(
        type(worlds) is list and len(worlds) == len(sizes),
        "the report must hold one world for each declared world size",
    )
    rebuilt = [
        _world(entry, world_size, parsed, max_ns)
        for entry, world_size in zip(worlds, sizes)
    ]
    _require(
        sum(entry["elapsed_ns"] for entry in worlds) <= run["elapsed_ns"],
        "the elapsed times of the worlds sum to more than the elapsed time of "
        "the run",
    )
    _same(
        report["fit"],
        {
            "method": FIT_METHOD,
            "residual_rule": RESIDUAL_RULE,
            "can_say": list(CAN_SAY),
            "cannot_say": list(CANNOT_SAY),
        },
        "the fit texts",
    )
    _same(report["ring"], _ring(rebuilt, parsed), "the ring comparison")
    _same(report["verification"], verification_scope(), "the verification scope")
    summary = _summary(report, label)
    _same(report["summary"], summary, "the summary")
    return {
        "report_sha256": report[REPORT_DIGEST_FIELD],
        "measured": report["measured"],
        "scope": report["measurement_scope"],
        **summary,
    }
