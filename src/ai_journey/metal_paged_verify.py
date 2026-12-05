"""Independent verification of sealed Day 86 reports, on the CPU alone.

A device output cannot be observed again, so verification rebuilds every
fact that the seed and the stored digests fix, with its own code: the
lengths of the memory mix, the inputs of each case, point and mix, each
block placement and its table digest, the sentinel row counts, the float64
decode reference by its declared algorithm, the bound of every value, each
launch, and each pipeline verdict from the recorded limits. An output whose
values all equal the rounded reference must hash to that reference plus
its sentinel guard rows and must record its errors exactly. Any other
output records a digest of another buffer, a count of 1 to n differing
values, and errors within its bounds: its largest error must lie from its
bound ratio times the smallest bound to that ratio times the largest
bound. The checks of the timing points and of the memory mix meet the same
rule, and the PyTorch checks meet it against the sanity bound.

Besides the label and rule texts of the run, the verifier uses three
modules of the run that measure nothing: the config parser checks the
bounds, the kernel registry gives each kernel's text, group size and
threadgroup bytes, and the declared plan gives the hypotheses that the
report must seal, byte for byte. Its exp is the Day 79 verifier's exp64, so
a report verifies with the same bits on any IEEE host. It derives each
statistic, rate, model count, ratio, verdict, ceiling fraction, held
hypothesis, construction byte count, token share, memory difference, run
total and the summary from the raw records. Every section must match its
rebuild as canonical JSON, so a JSON type that changes, such as 1 for 1.0
or true for 1, fails too.

The CPU cannot recompute what only the GPU run saw. ``GPU_ONLY`` in the
report module names those fields: the raw samples, each output that
differs from the rounded reference, ``identical_repeats``, the probe
results, the pipeline limits, every allocator reading, the checks of the
points and of the mix, the warnings, the switches, the load averages, the
elapsed time of the run and the ceiling. The verifier checks their form and
their bounds only. Only ``ceiling=`` checks the digests, rate, kernel,
buffer and load averages of the ceiling against its report. A matching
digest shows internal consistency; it cannot prove that a timing was
observed or that a GPU ran.
"""

from __future__ import annotations

import math
import re
from hashlib import sha256

import numpy

from .kernel_metal_report import (
    INJECTED_BACKEND,
    MEASUREMENT_LABEL,
    MEASUREMENT_SCOPE,
    SYNTHETIC_LABEL,
    SYNTHETIC_SCOPE,
)
from .kernel_metal_runtime import BACKEND
from .matmul_tiled_report import SYNCHRONIZATION
from .matmul_tiled_verify import (
    MatmulTiledVerificationError,
    _digest,
    _exact,
    _limits,
    _load,
    _switches,
    _timing,
    _warnings,
)
from .memory_access_benchmark import INJECTED_TIMER, PERCENTILE_METHOD, TIMER
from .metal_fused_ceiling import BandwidthCeiling
from .metal_fused_verify import MetalFusedVerificationError
from .metal_fused_verify import _ceiling as _bandwidth
from .metal_fused_verify import _environment
from .metal_fused_verify import _exp
from .metal_fused_verify import _probe as _exp_probe
from .metal_paged_benchmark import TRAFFIC_MODEL
from .metal_paged_config import COMPULSORY, MetalPagedConfig, config_from_mapping
from .metal_paged_correctness import RULES, SENTINELS
from .metal_paged_memory import CONSTRUCTION, COUNTERS_CANNOT_SHOW, COUNTERS_MEASURE
from .metal_paged_plan import PLAN, TORCH_CALL, plan_mapping, plan_sha256
from .metal_paged_reference import BOUND, DISTRIBUTIONS, REFERENCE, VENDOR_BOUND
from .metal_paged_report import (
    CHECK_RULE,
    MEASUREMENT_BOUNDARY,
    REPORT_DIGEST_FIELD,
    REPORT_KIND,
    SYNTHETIC_BOUNDARY,
    verification_scope,
)
from .metal_paged_source import KERNELS, MetalPagedError, library_sha256
from .metal_paged_speedup import FRACTION_RULE, HYPOTHESIS_RULE, RATIO_RULE

_NS = 1_000_000_000
_MAX_CALLS = 4096
_HEADS = 8
_GROUP = 256
_SIMD_GROUPS = 8
_BLOCKS = (8, 16, 32)
_PAGED = ("p1_b8", "p1_b16", "p1_b32")
_C1, _SDPA = "c1", "torch_sdpa"
_KERNEL_SIDES = (*_PAGED, _C1)
_SIDES = (*_KERNEL_SIDES, _SDPA)
_GUARD = 4
_PAD = 3
_SENTINEL = 0x7FC00000
_UNIT = 2.0**-24
_REF_UNIT = 2.0**-53
_EXP_ERROR = 4 * 2.0**-23
_FLUSH = 2.0**-126
_FLOOR = 2.0**-125
_VENDOR_UNIT = 2.0**-14
_VENDOR_FLOOR = 2.0**-100
_LOG_MAX = 88.72283905206835
# The rounding slack of err / bound and of ratio * bound in float64.
_SLACK = 1e-12
_MAX_BYTES = 1 << 40
_COUNTERS = ("current_bytes", "driver_bytes")
_READINGS = ("before", "after_allocation", "after_call", "peak_during_call")
_FEWER = "pipeline_allows_fewer_threads_than_the_group"
_WIDE = "pipeline_simd_width_is_not_32"
_BYTES = "static_threadgroup_bytes_differ_from_the_text"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FIELDS = {
    "schema_version",
    "kind",
    "measured",
    "measurement_scope",
    "label",
    "evidence_boundary",
    "backend",
    "timer",
    "percentile_method",
    "config",
    "config_sha256",
    "plan",
    "environment",
    "torch_mps_switches",
    "host_load",
    "warnings",
    "shaders",
    "planned_work",
    "ceiling",
    "exp_probe",
    "correctness",
    "benchmark",
    "memory",
    "speedup",
    "verification",
    "run",
    "summary",
    REPORT_DIGEST_FIELD,
}


class MetalPagedVerificationError(MetalPagedError):
    """Raised when a sealed report does not survive independent recomputation."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MetalPagedVerificationError(message)


def _hash(array: numpy.ndarray, code: str) -> str:
    return sha256(numpy.ascontiguousarray(array).astype(code).tobytes()).hexdigest()


def _gamma(count: int, unit: float = _UNIT) -> float:
    product = count * unit
    return product / (1 - product)


def _product(base: float, count: int) -> float:
    value = 1.0
    for _ in range(count):
        value *= base
    return value


def _number(value: object, low: float = 0.0, high: float = math.inf) -> bool:
    return type(value) is float and math.isfinite(value) and low <= value <= high


def _count(value: object, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def _scale(d: int) -> float:
    return float(numpy.float32(1.0 / numpy.sqrt(float(d))))


class _Layout:
    """The verifier's own decode batch."""

    def __init__(self, lengths: list[int], d: int) -> None:
        self.lengths = list(lengths)
        self.d = d
        self.sequences = len(lengths)
        self.groups = _HEADS * self.sequences
        self.tokens = sum(lengths)
        self.longest = max(lengths)
        self.offsets = numpy.concatenate(
            ([0], numpy.cumsum(_HEADS * numpy.asarray(lengths, dtype=numpy.int64))[:-1])
        )

    def blocks(self, block: int) -> int:
        return sum(-(-n // block) for n in self.lengths)

    def kv_bytes(self) -> int:
        return 2 * 4 * _HEADS * self.tokens * self.d

    def compulsory(self) -> int:
        return self.kv_bytes() + 2 * 4 * self.groups * self.d

    def mapping(self) -> dict[str, object]:
        lengths = numpy.asarray(self.lengths, dtype=numpy.uint32)
        return {
            "sequences": self.sequences,
            "heads": _HEADS,
            "head_dim": self.d,
            "groups": self.groups,
            "tokens": self.tokens,
            "shortest": min(self.lengths),
            "longest": self.longest,
            "dense": len(set(self.lengths)) == 1,
            "blocks": {str(block): self.blocks(block) for block in _BLOCKS},
            "lengths_sha256": _hash(lengths, "<u4"),
        }

    def launch(self, side: str) -> dict[str, object]:
        if side == _C1:
            name = f"paged_c1_d{self.d}"
        else:
            name = f"paged_p1_b{_BLOCKS[_PAGED.index(side)]}_d{self.d}"
        threads = self.groups * _GROUP
        return {
            "kernel": name,
            "extent": [threads],
            "group_size": [_GROUP],
            "groups": [self.groups],
            "threads": [threads],
            "threads_per_group": _GROUP,
            "launched_threads": threads,
            "active_threads": threads,
            "padding_threads": 0,
        }

    def sequence(self, buffers, index: int):
        q, k, v = buffers
        n, d = self.lengths[index], self.d
        start = int(self.offsets[index])
        rows = slice(start, start + _HEADS * n)
        return (
            q.reshape(-1, d)[index * _HEADS : (index + 1) * _HEADS],
            k.reshape(-1, d)[rows].reshape(_HEADS, n, d),
            v.reshape(-1, d)[rows].reshape(_HEADS, n, d),
        )


def _draw(seed: int, stream: int, index: int, layout: _Layout, name: str):
    generator = numpy.random.default_rng([seed, stream, index])
    queries, keys = layout.groups * layout.d, _HEADS * layout.tokens * layout.d
    if name == "wide_scores":
        q = (5.0 * generator.standard_normal(queries)).astype(numpy.float32)
        k = (5.0 * generator.standard_normal(keys)).astype(numpy.float32)
        return q, k, generator.standard_normal(keys, dtype=numpy.float32)
    q = generator.standard_normal(queries, dtype=numpy.float32)
    k = generator.standard_normal(keys, dtype=numpy.float32)
    if name == "offset_values":
        return q, k, (1000.0 + generator.standard_normal(keys)).astype(numpy.float32)
    return q, k, generator.standard_normal(keys, dtype=numpy.float32)


def _digests(buffers) -> dict[str, str]:
    return {f"{name}_sha256": _hash(b, "<f4") for name, b in zip("qkv", buffers)}


def _placement(seed, stream, index, layout: _Layout, block: int, free: int) -> dict:
    used = layout.blocks(block)
    generator = numpy.random.default_rng([seed, stream, index, block])
    tables = generator.permutation(used + free)[:used].astype(numpy.uint32)
    return {
        "block": block,
        "pool_blocks": used + free,
        "used_blocks": used,
        "free_blocks": free,
        "tables_sha256": _hash(tables, "<u4"),
    }


def _norm(rows: numpy.ndarray) -> numpy.ndarray:
    total = numpy.zeros(rows.shape[:-1], dtype=numpy.float64)
    for column in range(rows.shape[-1]):
        total = total + rows[..., column] * rows[..., column]
    return numpy.sqrt(total)


def _head(q, k, v, factor: float):
    """The declared float64 reference and bound of one sequence and head."""

    n, d = k.shape
    blocks = -(-n // 8)
    steps = -(-blocks // _SIMD_GROUPS) + 1
    q64, k64, v64 = (array.astype(numpy.float64) for array in (q, k, v))
    scores = numpy.zeros(n, dtype=numpy.float64)
    for column in range(d):
        scores = scores + q64[column] * k64[:, column]
    scores = scores * factor
    top, low = scores.max(), scores.min()
    weights = _exp(scores - top)
    size = numpy.abs(v64)
    wide = numpy.concatenate((v64, size, numpy.ones((n, 1))), axis=1)
    sums = (weights[None, :, None] * wide[None, :, :]).sum(axis=1)[0]
    output = sums[:d] / sums[-1]
    mean = sums[d:-1] / sums[-1]
    product = factor * float(_norm(q64[None])[0]) * float(_norm(k64).max())
    g = _gamma(d + 2) * product
    r = _gamma(d + 2, _REF_UNIT) * product
    shift = 2.0 * (g + r) + 2.0 * _UNIT * ((top - low) + 2.0 * g)
    growth = _product(1 + _EXP_ERROR, steps + 1) * _product(1.0 + _UNIT, 2 * steps + 2)
    a = float(_exp(numpy.asarray([shift]))[0]) * growth - 1.0
    e = (1.0 + a) * (1.0 + _gamma(n + 2 * steps + 64)) - 1.0
    _require(e < 0.5, "the decode bound is too weak to use")
    relative = 2.0 * e / (1.0 - e) * (1.0 + _UNIT) + _UNIT
    relative = relative + 4.0 * _gamma(n + 70, _REF_UNIT)
    tail = 4.0 * (n + 2 * steps + 2) * _FLUSH * size.max(axis=0) + _FLOOR
    return (
        output,
        mean * relative + tail,
        _VENDOR_UNIT * mean + _VENDOR_FLOOR,
        float(top),
    )


def _groups(groups: int, count: int | None) -> numpy.ndarray:
    if count is None or count >= groups:
        return numpy.arange(groups, dtype=numpy.int64)
    return numpy.unique(numpy.rint(numpy.linspace(0, groups - 1, count))).astype(
        numpy.int64
    )


def _reference(layout: _Layout, buffers, count: int | None):
    chosen = _groups(layout.groups, count)
    wanted = set(chosen.tolist())
    rows = {}
    factor = _scale(layout.d)
    for index in sorted({group // _HEADS for group in wanted}):
        q, k, v = layout.sequence(buffers, index)
        for head in range(_HEADS):
            if index * _HEADS + head in wanted:
                rows[index * _HEADS + head] = _head(q[head], k[head], v[head], factor)
    ordered = [rows[int(group)] for group in chosen]
    return (
        chosen,
        numpy.stack([row[0] for row in ordered]),
        numpy.stack([row[1] for row in ordered]),
        numpy.stack([row[2] for row in ordered]),
        max(row[3] for row in ordered),
    )


def _admission(name: str, limits: dict) -> dict[str, object]:
    kernel = KERNELS[name]
    reason = None
    if limits["max_threads_per_threadgroup"] < kernel.group_size:
        reason = _FEWER
    elif limits["thread_execution_width"] != 32:
        reason = _WIDE
    elif limits["static_threadgroup_memory_bytes"] != kernel.threadgroup_bytes:
        reason = _BYTES
    return {
        "kernel": name,
        "admitted": reason is None,
        "reason": reason,
        "required_threads": kernel.group_size,
        "allowed_threads": limits["max_threads_per_threadgroup"],
        "thread_execution_width": limits["thread_execution_width"],
        "declared_threadgroup_bytes": kernel.threadgroup_bytes,
        "static_threadgroup_bytes": limits["static_threadgroup_memory_bytes"],
    }


def _shaders(section: object) -> None:
    kernels = section.get("kernels") if type(section) is dict else None
    _require(
        type(kernels) is list and len(kernels) == len(KERNELS),
        "the shader section must hold every kernel",
    )
    rebuilt, admissions = [], []
    for entry, (name, kernel) in zip(kernels, KERNELS.items()):
        _require(type(entry) is dict, "a kernel record must be a JSON object")
        limits = _limits(entry.get("limits"))
        rebuilt.append({**kernel.to_mapping(), "limits": limits})
        admissions.append(_admission(name, limits))
    expected = {
        "library_sha256": library_sha256(),
        "kernels": rebuilt,
        "admissions": admissions,
    }
    _require(_exact(section, expected), "shader section does not recompute")
    _require(
        all(entry["admitted"] for entry in admissions),
        "a report needs every pipeline admitted",
    )


def _error_fits(error: float, ratio: float, bound: numpy.ndarray) -> bool:
    """Whether a largest error agrees with its bound ratio and the bounds."""

    low = ratio * float(bound.min()) * (1 - _SLACK)
    high = ratio * float(bound.max()) * (1 + _SLACK)
    return low <= error <= high


def _errors(entry: object, keys: set[str], size: int, bound, label: str) -> None:
    _require(
        type(entry) is dict
        and set(entry) == keys
        and _number(entry["max_abs_error"])
        and _number(entry["max_bound_ratio"], 0.0, 1.0)
        and _count(entry["differing_from_rounded_reference"], 0, size)
        and _error_fits(entry["max_abs_error"], entry["max_bound_ratio"], bound),
        f"{label} breaks its bound or its record form",
    )


def _rounded_errors(entry: dict, output, bound, label: str) -> None:
    error = numpy.abs(output.astype(numpy.float32).astype(numpy.float64) - output)
    _require(
        _exact(entry["max_abs_error"], float(error.max()))
        and _exact(entry["max_bound_ratio"], float(numpy.max(error / bound))),
        f"{label} claims the rounded reference but does not rebuild it",
    )


_CHECK = {"max_abs_error", "max_bound_ratio", "differing_from_rounded_reference"}


def _check(entry: object, label: str, output, bound) -> dict[str, object]:
    _errors(entry, _CHECK, output.size, bound, label)
    if entry["differing_from_rounded_reference"] == 0:
        _rounded_errors(entry, output, bound, label)
    return entry


def _output(entry: object, layout: _Layout, output, bound, label: str) -> None:
    _errors(
        entry,
        {"launch", "buffer_sha256", "identical_repeats", *_CHECK},
        output.size,
        bound,
        label,
    )
    _require(
        isinstance(entry["buffer_sha256"], str)
        and _SHA256.fullmatch(entry["buffer_sha256"]) is not None
        and type(entry["identical_repeats"]) is bool,
        f"{label} must hold a buffer digest and the repeat flag",
    )
    buffer = numpy.full((layout.groups + _GUARD, layout.d), _SENTINEL, numpy.uint32)
    buffer = buffer.view(numpy.float32)
    buffer[: layout.groups] = output.astype(numpy.float32)
    matches = _hash(buffer.reshape(-1), "<f4") == entry["buffer_sha256"]
    if entry["differing_from_rounded_reference"] == 0:
        _require(matches, f"{label} claims the rounded reference but hashes otherwise")
        _rounded_errors(entry, output, bound, label)
    else:
        _require(not matches, f"{label} counts differences in the rounded reference")


def _cases(section: object, config: MetalPagedConfig) -> list[dict[str, object]]:
    cases = config.correctness.cases
    _require(
        type(section) is list and len(section) == len(cases),
        "correctness cases do not cover the config",
    )
    rebuilt = []
    for index, (entry, case) in enumerate(zip(section, cases)):
        label = f"case {index}"
        _require(
            type(entry) is dict and type(entry.get("outputs")) is dict,
            f"{label} must be a JSON object with its outputs",
        )
        layout = _Layout(list(case.lengths), case.head_dim)
        buffers = _draw(config.seed, 0, index, layout, case.inputs)
        _, output, bound, _, top = _reference(layout, buffers, None)
        outputs = entry["outputs"]
        for side in _KERNEL_SIDES:
            _output(outputs.get(side), layout, output, bound, f"{label} {side}")
        stride = layout.longest + _PAD
        placements = {}
        for block in _BLOCKS:
            placement = _placement(
                config.seed, 0, index, layout, block, case.free_blocks
            )
            placement["sentinel_rows"] = _HEADS * (
                placement["pool_blocks"] * block - layout.tokens
            )
            placements[str(block)] = placement
        expected = {
            "index": index,
            "case": case.to_mapping(),
            "layout": layout.mapping(),
            "repeats": config.correctness.repeats,
            **_digests(buffers),
            "placements": placements,
            "contiguous": {
                "stride": stride,
                "sentinel_rows": _HEADS * (layout.sequences * stride - layout.tokens),
            },
            "reference_sha256": _hash(output, "<f8"),
            "bound_sha256": _hash(bound, "<f8"),
            "max_score": top,
            "unscaled_exp_overflows": not top < _LOG_MAX,
            "outputs": {
                side: {**outputs[side], "launch": layout.launch(side)}
                for side in _KERNEL_SIDES
            },
        }
        _require(_exact(entry, expected), f"{label} does not rebuild from the seed")
        rebuilt.append(expected)
    return rebuilt


def _modeled(side: str, layout: _Layout) -> int | None:
    if side in _PAGED:
        blocks = layout.blocks(_BLOCKS[_PAGED.index(side)])
        return layout.compulsory() + 4 * (_HEADS * blocks + 2 * layout.groups)
    if side == _C1:
        return layout.compulsory() + 8 * layout.groups
    return None


def _side(entry: object, name: str, calls: int, compulsory: int, modeled, config):
    repeats = config.benchmark.repeats
    samples = entry.get("samples_ns") if type(entry) is dict else None
    _require(
        type(samples) is list
        and len(samples) == repeats
        and all(type(sample) is int and sample > 0 for sample in samples),
        f"{name} samples_ns must hold {repeats} positive integers",
    )
    timing = _timing(samples)
    moved = compulsory * calls
    return {
        "implementation": name,
        "calls_per_sample": calls,
        "warmup": config.benchmark.warmup,
        "repeats": repeats,
        "samples_ns": samples,
        "timing": timing,
        "median_ns_per_call": timing["median_ns"] / calls,
        "iqr_ns_per_call": timing["iqr_ns"] / calls,
        "compulsory_bytes_per_call": compulsory,
        "modeled_bytes_per_call": modeled,
        "effective_gb_per_second": moved / timing["median_ns"],
        "iqr_effective_gb_per_second": [
            moved / timing["p75_ns"],
            moved / timing["p25_ns"],
        ],
        "modeled_gb_per_second": None
        if modeled is None
        else modeled * calls / timing["median_ns"],
    }


def _points(section: object, config: MetalPagedConfig) -> list[dict[str, object]]:
    timing = config.benchmark
    points = timing.points()
    _require(
        type(section) is list and len(section) == len(points),
        "benchmark points do not cover the shapes",
    )
    rebuilt = []
    for entry, point in zip(section, points):
        label = f"point {point.index}"
        _require(type(entry) is dict, f"{label} must be a JSON object")
        shape = point.shape
        layout = _Layout([shape.context] * shape.batch, shape.head_dim)
        buffers = _draw(config.seed, 1, point.index, layout, timing.inputs)
        _, output, bound, vendor, _ = _reference(layout, buffers, timing.check_groups)
        compulsory = layout.compulsory()
        calls = max(1, -(-timing.target_bytes_per_sample // compulsory))
        _require(calls <= _MAX_CALLS, f"a sample exceeds {_MAX_CALLS} calls")
        recorded, checks = entry.get("sides"), entry.get("checks")
        _require(
            type(recorded) is dict and type(checks) is dict,
            f"{label} sides and checks must be objects",
        )
        expected = {
            "index": point.index,
            "batch": shape.batch,
            "context": shape.context,
            "head_dim": shape.head_dim,
            "layout": layout.mapping(),
            "launches": {side: layout.launch(side) for side in _KERNEL_SIDES},
            **_digests(buffers),
            "placements": {
                str(block): _placement(config.seed, 1, point.index, layout, block, 0)
                for block in _BLOCKS
            },
            "check_groups": timing.check_groups,
            "reference_sha256": _hash(output, "<f8"),
            "compulsory_bytes_per_call": compulsory,
            "side_order": list(_SIDES),
            "sides": {
                side: _side(
                    recorded.get(side),
                    side,
                    calls,
                    compulsory,
                    _modeled(side, layout),
                    config,
                )
                for side in _SIDES
            },
            "checks": {
                side: _check(
                    checks.get(side),
                    f"the check of {side} at {label}",
                    output,
                    vendor if side == _SDPA else bound,
                )
                for side in _SIDES
            },
        }
        del buffers
        _require(
            _exact(entry, expected),
            f"{label} does not recompute from its seed, samples and readings",
        )
        rebuilt.append(expected)
    return rebuilt


def _construction(side: str, layout: _Layout) -> dict[str, int]:
    rows = 2 * 4 * layout.groups * layout.d
    padded = 2 * 4 * _HEADS * layout.sequences * layout.longest * layout.d
    if side in _PAGED:
        block = _BLOCKS[_PAGED.index(side)]
        used = layout.blocks(block)
        pool = 2 * 4 * used * _HEADS * block * layout.d
        return {
            "kv": pool,
            "index": 4 * (used + 2 * layout.sequences),
            "query_output": rows,
        }
    if side == _C1:
        index = 4 * (layout.groups + layout.sequences)
        return {"kv": padded, "index": index, "query_output": rows}
    return {
        "kv": padded,
        "index": layout.sequences * layout.longest,
        "query_output": rows,
    }


def _tokens(layout: _Layout) -> dict[str, object]:
    padded = layout.sequences * layout.longest
    paged = {}
    for block in _BLOCKS:
        allocated = layout.blocks(block) * block
        paged[str(block)] = {
            "blocks": layout.blocks(block),
            "allocated_tokens": allocated,
            "waste_tokens": allocated - layout.tokens,
            "token_share": layout.tokens / allocated,
        }
    return {
        "tokens": layout.tokens,
        "paged": paged,
        "contiguous": {
            "allocated_tokens": padded,
            "pad_tokens": padded - layout.tokens,
            "token_share": layout.tokens / padded,
        },
    }


def _readings(entry: object, side: str) -> dict[str, object]:
    readings = entry.get("readings") if type(entry) is dict else None
    _require(
        type(readings) is dict
        and set(readings) == {*_READINGS, "polls"}
        and _count(readings["polls"], 1, _MAX_BYTES)
        and all(
            type(readings[name]) is dict
            and set(readings[name]) == set(_COUNTERS)
            and all(
                _count(readings[name][counter], 0, _MAX_BYTES) for counter in _COUNTERS
            )
            for name in _READINGS
        ),
        f"the memory readings of {side} do not match the form",
    )
    return readings


def _mix(section: object, config: MetalPagedConfig) -> dict[str, object]:
    _require(type(section) is dict, "the memory mix must be a JSON object")
    controls = config.memory
    generator = numpy.random.default_rng([config.seed, 2, 0, 1])
    lengths = generator.integers(
        1, controls.max_length, size=controls.sequences, endpoint=True
    )
    layout = _Layout([int(n) for n in lengths], controls.head_dim)
    buffers = _draw(config.seed, 2, 0, layout, controls.inputs)
    _, output, bound, vendor, _ = _reference(layout, buffers, None)
    recorded, checks = section.get("sides"), section.get("checks")
    _require(
        type(recorded) is dict and set(recorded) == set(_SIDES),
        "memory must cover the five sides",
    )
    _require(type(checks) is dict, "the memory checks must be an object")
    sides = {}
    for side in _SIDES:
        readings = _readings(recorded[side], side)
        built = _construction(side, layout)
        sides[side] = {
            "readings": readings,
            "construction": CONSTRUCTION["p1" if side in _PAGED else side],
            "construction_bytes": built,
            "known_construction_bytes": sum(built.values()),
            "allocated_current_bytes": readings["after_allocation"]["current_bytes"]
            - readings["before"]["current_bytes"],
            "peak_current_over_allocation_bytes": readings["peak_during_call"][
                "current_bytes"
            ]
            - readings["after_allocation"]["current_bytes"],
            "peak_driver_over_before_bytes": readings["peak_during_call"][
                "driver_bytes"
            ]
            - readings["before"]["driver_bytes"],
        }
    contiguous = sides[_C1]["construction_bytes"]["kv"]
    allocated = sides[_C1]["allocated_current_bytes"]
    expected = {
        "lengths": layout.lengths,
        "layout": layout.mapping(),
        **_digests(buffers),
        "placements": {
            str(block): _placement(config.seed, 2, 0, layout, block, 0)
            for block in _BLOCKS
        },
        "reference_sha256": _hash(output, "<f8"),
        "tokens": _tokens(layout),
        "sides": sides,
        "kv_over_contiguous": {
            side: sides[side]["construction_bytes"]["kv"] / contiguous
            for side in _PAGED
        },
        "allocated_over_contiguous": {
            side: sides[side]["allocated_current_bytes"] / allocated for side in _PAGED
        }
        if allocated > 0
        else None,
        "checks": {
            side: _check(
                checks.get(side),
                f"the memory check of {side}",
                output,
                vendor if side == _SDPA else bound,
            )
            for side in _SIDES
        },
    }
    _require(
        _exact(section, expected),
        "the memory mix does not recompute from its seed and readings",
    )
    return expected


def _ratio(first: dict, second: dict, minimum: float) -> dict[str, object]:
    one, two = first["timing"], second["timing"]
    ratio = two["median_ns"] / one["median_ns"]
    ahead, behind = one["p75_ns"] < two["p25_ns"], two["p75_ns"] < one["p25_ns"]
    verdict = "no_clear_difference"
    if ratio >= minimum and ahead:
        verdict = "faster"
    elif 1 / ratio >= minimum and behind:
        verdict = "slower"
    return {
        "first": first["implementation"],
        "second": second["implementation"],
        "ratio": ratio,
        "iqr_separated": ahead or behind,
        "verdict": verdict,
    }


def _rate(entry: dict, bandwidth: float) -> dict[str, object]:
    modeled = entry["modeled_gb_per_second"]
    return {
        "median_ns_per_call": entry["median_ns_per_call"],
        "iqr_ns_per_call": entry["iqr_ns_per_call"],
        "effective_gb_per_second": entry["effective_gb_per_second"],
        "iqr_effective_gb_per_second": list(entry["iqr_effective_gb_per_second"]),
        "modeled_gb_per_second": modeled,
        "effective_fraction_of_bandwidth": entry["effective_gb_per_second"] / bandwidth,
        "modeled_fraction_of_bandwidth": None
        if modeled is None
        else modeled / bandwidth,
    }


def _speedup(points, bandwidth: float, minimum: float, version: str):
    rows = []
    for point in points:
        sides = point["sides"]
        steps = []
        for step in PLAN:
            if point["batch"] not in step.batches:
                continue
            verdict = _ratio(sides[step.first], sides[step.base], minimum)
            steps.append(
                {
                    "step": step.step,
                    **verdict,
                    "predicted": list(step.predicted),
                    "held": verdict["verdict"] in step.predicted,
                }
            )
        rows.append(
            {
                "index": point["index"],
                "batch": point["batch"],
                "context": point["context"],
                "head_dim": point["head_dim"],
                "rates": {side: _rate(sides[side], bandwidth) for side in _SIDES},
                "steps": steps,
            }
        )
    hypotheses = []
    for step in PLAN:
        judged = [
            (row["index"], entry["held"])
            for row in rows
            for entry in row["steps"]
            if entry["step"] == step.step
        ]
        hypotheses.append(
            {
                "step": step.step,
                "batches": list(step.batches),
                "predicted": list(step.predicted),
                "held_at": [index for index, held in judged if held],
                "missed_at": [index for index, held in judged if not held],
            }
        )
    return {
        "vendor": f"{TORCH_CALL}, PyTorch {version}",
        "ratio_rule": RATIO_RULE,
        "hypothesis_rule": HYPOTHESIS_RULE,
        "fraction_rule": FRACTION_RULE,
        "min_faster_ratio": minimum,
        "bandwidth_gb_per_second": bandwidth,
        "points": rows,
        "hypotheses": hypotheses,
    }


def _planned(config: MetalPagedConfig) -> dict[str, int]:
    timing = config.benchmark
    samples = timing.warmup + timing.repeats
    calls = moved = 0
    points = timing.points()
    for point in points:
        shape = point.shape
        layout = _Layout([shape.context] * shape.batch, shape.head_dim)
        work = layout.compulsory()
        batch = max(1, -(-timing.target_bytes_per_sample // work))
        calls += 5 * samples * batch
        moved += 5 * samples * batch * work
    cases = config.correctness.cases
    return {
        "correctness_cases": len(cases),
        "correctness_launches": len(cases) * 4 * config.correctness.repeats,
        "benchmark_points": len(points),
        "sides_per_point": 5,
        "timed_samples": 5 * len(points) * timing.repeats,
        "calls": calls,
        "compulsory_bytes": moved,
        "memory_sequences": config.memory.sequences,
    }


def _summary(label, cases, probe, points, gains, mix, captured, load) -> dict:
    outputs = [
        (side, case["outputs"][side]) for case in cases for side in _KERNEL_SIDES
    ]
    return {
        "label": label,
        "correctness_cases": len(cases),
        "max_bound_ratio": {
            side: max(e["max_bound_ratio"] for name, e in outputs if name == side)
            for side in _KERNEL_SIDES
        },
        "identical_repeats": {
            side: all(e["identical_repeats"] for name, e in outputs if name == side)
            for side in _KERNEL_SIDES
        },
        "sentinel_rows": sum(
            entry["sentinel_rows"]
            for case in cases
            for entry in (*case["placements"].values(), case["contiguous"])
        ),
        "unscaled_exp_overflow_cases": [
            case["index"] for case in cases if case["unscaled_exp_overflows"]
        ],
        "probe_max_ulps": probe["max_ulps"],
        "benchmark_points": len(points),
        "timed_samples": sum(
            len(side["samples_ns"])
            for point in points
            for side in point["sides"].values()
        ),
        "points": [
            {
                "index": row["index"],
                "batch": row["batch"],
                "context": row["context"],
                "head_dim": row["head_dim"],
                "median_us_per_call": {
                    side: row["rates"][side]["median_ns_per_call"] / 1e3
                    for side in _SIDES
                },
                "effective_gb_per_second": {
                    side: row["rates"][side]["effective_gb_per_second"]
                    for side in _SIDES
                },
                "verdicts": {step["step"]: step["verdict"] for step in row["steps"]},
            }
            for row in gains["points"]
        ],
        "hypotheses": {
            record["step"]: {
                "held": len(record["held_at"]),
                "missed": len(record["missed_at"]),
            }
            for record in gains["hypotheses"]
        },
        "memory": {
            "tokens": mix["tokens"]["tokens"],
            "kv_bytes": {
                side: mix["sides"][side]["construction_bytes"]["kv"] for side in _SIDES
            },
            "allocated_current_bytes": {
                side: mix["sides"][side]["allocated_current_bytes"] for side in _SIDES
            },
            "kv_over_contiguous": mix["kv_over_contiguous"],
        },
        "bandwidth_gb_per_second": gains["bandwidth_gb_per_second"],
        "warnings": captured["count"],
        "load_average_before": load["before"],
        "load_average_after": load["after"],
    }


def _labels(report: dict[str, object]) -> tuple[bool, str, str]:
    _require(
        report["timer"] in (TIMER, INJECTED_TIMER)
        and report["backend"] in (BACKEND, INJECTED_BACKEND)
        and report["percentile_method"] == PERCENTILE_METHOD,
        "measurement method fields were changed",
    )
    measured = report["timer"] == TIMER and report["backend"] == BACKEND
    _require(
        report["measured"] is measured,
        "only the host timer and torch.mps.compile_shader make a measurement",
    )
    scope, label, boundary = (
        (MEASUREMENT_SCOPE, MEASUREMENT_LABEL, MEASUREMENT_BOUNDARY)
        if measured
        else (SYNTHETIC_SCOPE, SYNTHETIC_LABEL, SYNTHETIC_BOUNDARY)
    )
    _require(
        report["measurement_scope"] == scope
        and report["label"] == label
        and _exact(report["evidence_boundary"], boundary),
        "evidence labels or boundary were weakened",
    )
    return measured, scope, label


def _verify(report: object, supplied, ceiling) -> dict[str, object]:
    _require(type(report) is dict, "report must be a JSON object")
    _require(set(report) == _FIELDS, "report fields do not match the schema")
    _require(
        type(report["schema_version"]) is int and report["schema_version"] == 1,
        "unsupported report schema",
    )
    _require(report["kind"] == REPORT_KIND, "unexpected report kind")
    _require(
        report[REPORT_DIGEST_FIELD] == _digest(report),
        "report digest does not match its content",
    )
    measured, scope, label = _labels(report)
    config = config_from_mapping(report["config"])
    _require(_exact(report["config"], config.to_mapping()), "config is not canonical")
    _require(
        isinstance(report["config_sha256"], str)
        and report["config_sha256"] == config.fingerprint(),
        "config digest does not match the embedded config",
    )
    if supplied is not None:
        _require(
            supplied.fingerprint() == config.fingerprint(),
            "report was not made from the supplied config",
        )
    _require(
        _exact(report["plan"], {**plan_mapping(), "sha256": plan_sha256()}),
        "the report does not seal the declared plan and its hypotheses",
    )
    _environment(report["environment"], measured)
    bandwidth = _bandwidth(report["ceiling"], measured, report["environment"])
    if ceiling is not None:
        _require(
            _exact(report["ceiling"], ceiling.to_mapping()),
            "report was not made with the supplied ceiling report",
        )
    _switches(report["torch_mps_switches"])
    _load(report["host_load"])
    captured = _warnings(report["warnings"])
    _shaders(report["shaders"])
    _require(
        _exact(report["planned_work"], _planned(config)),
        "planned work does not match the config",
    )
    probe = report["exp_probe"]
    _exp_probe(probe)
    correctness = report["correctness"]
    _require(type(correctness) is dict, "correctness must be a JSON object")
    cases = _cases(correctness.get("cases"), config)
    expected = {
        "heads": _HEADS,
        "reference": REFERENCE,
        "bound": BOUND,
        "distributions": dict(DISTRIBUTIONS),
        "sentinels": SENTINELS,
        "sentinel_float32_bits": _SENTINEL,
        "output_guard_rows": _GUARD,
        "contiguous_pad_rows": _PAD,
        "rules": RULES,
        "cases": cases,
    }
    _require(_exact(correctness, expected), "correctness section does not recompute")
    benchmark = report["benchmark"]
    _require(type(benchmark) is dict, "benchmark must be a JSON object")
    points = _points(benchmark.get("points"), config)
    expected = {
        "device": "mps",
        "inputs": config.benchmark.inputs,
        "synchronization": SYNCHRONIZATION,
        "sides": list(_SIDES),
        "torch_call": TORCH_CALL,
        "compulsory": COMPULSORY,
        "traffic_model": dict(TRAFFIC_MODEL),
        "vendor_bound": VENDOR_BOUND,
        "check_rule": CHECK_RULE,
        "points": points,
    }
    _require(_exact(benchmark, expected), "benchmark section does not recompute")
    memory = report["memory"]
    _require(type(memory) is dict, "memory must be a JSON object")
    mix = _mix(memory.get("mix"), config)
    _require(
        _exact(
            memory,
            {
                "measures": COUNTERS_MEASURE,
                "cannot_show": COUNTERS_CANNOT_SHOW,
                "construction": dict(CONSTRUCTION),
                "mix": mix,
            },
        ),
        "the memory method was changed",
    )
    version = report["environment"]["torch_version"]
    gains = _speedup(points, bandwidth, config.comparison.min_faster_ratio, version)
    _require(
        _exact(report["speedup"], gains),
        "the speedup rows or the hypotheses do not recompute from the samples",
    )
    _require(
        _exact(report["verification"], verification_scope()),
        "the verification scope was changed",
    )
    timed = sum(
        sum(side["samples_ns"]) for point in points for side in point["sides"].values()
    )
    run = report["run"]
    _require(
        type(run) is dict
        and set(run) == {"max_runtime_ns", "elapsed_ns", "timed_ns"}
        and _exact(run["max_runtime_ns"], config.benchmark.max_runtime_seconds * _NS)
        and _exact(run["timed_ns"], timed)
        and type(run["elapsed_ns"]) is int
        and timed <= run["elapsed_ns"] <= run["max_runtime_ns"],
        "run time does not cover its samples within the budget",
    )
    summary = _summary(
        label, cases, probe, points, gains, mix, captured, report["host_load"]
    )
    _require(_exact(report["summary"], summary), "summary does not reconcile")
    return {
        "kind": REPORT_KIND,
        "report_sha256": report[REPORT_DIGEST_FIELD],
        "config_sha256": report["config_sha256"],
        "plan_sha256": report["plan"]["sha256"],
        "ceiling_report_sha256": report["ceiling"]["report_sha256"],
        "measured": measured,
        "scope": scope,
        "label": label,
        "correctness_cases": summary["correctness_cases"],
        "benchmark_points": summary["benchmark_points"],
        "timed_samples": summary["timed_samples"],
        "max_bound_ratio": summary["max_bound_ratio"],
        "identical_repeats": summary["identical_repeats"],
        "sentinel_rows": summary["sentinel_rows"],
        "hypotheses": summary["hypotheses"],
        "points": summary["points"],
        "memory": summary["memory"],
        "bandwidth_gb_per_second": summary["bandwidth_gb_per_second"],
        "warnings": summary["warnings"],
        "load_average_before": summary["load_average_before"],
        "load_average_after": summary["load_average_after"],
    }


def verify_report(
    report: object,
    *,
    config: MetalPagedConfig | None = None,
    ceiling: BandwidthCeiling | None = None,
) -> dict[str, object]:
    """Verify a sealed report by recomputation, optionally against its inputs.

    Every failure, including malformed structure deep inside a section and a
    failure in a shared Day 76 or Day 79 check, is reported as
    ``MetalPagedVerificationError``.
    """

    if config is not None and not isinstance(config, MetalPagedConfig):
        raise TypeError("config must be a MetalPagedConfig")
    if ceiling is not None and not isinstance(ceiling, BandwidthCeiling):
        raise TypeError("ceiling must be a BandwidthCeiling")
    try:
        return _verify(report, config, ceiling)
    except MetalPagedVerificationError:
        raise
    except (
        MatmulTiledVerificationError,
        MetalFusedVerificationError,
        MetalPagedError,
    ) as error:
        raise MetalPagedVerificationError(str(error)) from error
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ArithmeticError,
        RecursionError,
        StopIteration,
    ) as error:
        raise MetalPagedVerificationError(
            f"report failed verification: {error}"
        ) from error
