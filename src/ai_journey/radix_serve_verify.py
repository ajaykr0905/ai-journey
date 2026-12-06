"""Independent verification of sealed Day 89 reports, on the CPU alone.

The verifier never imports torch and never runs the model. It rebuilds each
fact that the config, the reference outputs and the raw tick durations fix,
with its own code:

- the seal, the config digest, and the prompts of each workload, with a
  SHA-256 stream of its own. The chat history takes the reference outputs
  of the report;
- the schedule of each workload, mode and batch size, with a scheduler of
  its own over a trie of single tokens, in place of the radix tree of the
  run: each admission, hit, insert and eviction, and every tree count;
- the parameter count and the KV bytes per token, with closed forms;
- the rotation positions and the pass counts;
- each TTFT, TPOT and latency, each nearest-rank statistic, each throughput
  and range, and the tick-kind statistics;
- each least-squares fit and each TTFT explanation, with exact fractions;
- each KV byte count, and the summary.

Each section must equal its rebuild as canonical JSON, so 1, 1.0 and true
stay distinct. Besides the label and rule texts of the run, the verifier
uses one module of the run: the config parser checks the bounds.

The CPU cannot observe the run again. ``CANNOT_RECOMPUTE`` in the report
module names those fields: the tick durations, the reference outputs, the
model digest, the reference leads, the token checks, the MPS allocator
readings, the environment, the load averages and the elapsed times. The
verifier checks their form and bounds only. It requires every check count
to be complete, every mismatch to be zero and each lead to be above zero.
The timed passes run inside the run, so their wall times must sum to less
than its elapsed time, and the run must end within its budget. A matching
digest shows internal consistency. It cannot prove that a timing was
observed.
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
from .radix_serve_bench import LOAD_RULE
from .radix_serve_config import (
    MODES,
    RadixServeConfig,
    RadixServeError,
    parse_config,
)
from .radix_serve_report import (
    INJECTED_RUNNER,
    MEASUREMENT_BOUNDARY,
    MEASUREMENT_LABEL,
    MEASUREMENT_SCOPE,
    MEMORY_BOUNDARY,
    REAL_RUNNER,
    REPORT_KIND,
    REPORT_SCHEMA_VERSION,
    SYNTHETIC_BOUNDARY,
    SYNTHETIC_LABEL,
    SYNTHETIC_SCOPE,
    method,
    verification_scope,
)
from .serve_load_stats import STATISTICS_RULE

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
    "workloads",
    "model",
    "devices",
    "host_load",
    "checks",
    "sides",
    "fits",
    "explanations",
    "memory_boundary",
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
_WORKLOAD_FIELDS = {
    "workload",
    "requests",
    "prompt_tokens",
    "output_tokens",
    "workload_sha256",
    "outputs",
    "outputs_sha256",
    "min_lead",
}
_PASS_FIELDS = {"repeat", "position", "tick_ns", "load_before", "load_after"}
_DEVICE_MEMORY_FIELDS = {"start", "peak", "end"}
# The CPU side imports torch before any other device, so a skipped MPS side
# can only have one of the MPS reasons of serve_load_bench.device_status.
_SKIP_REASONS = ("pytorch_without_mps", "mps_unavailable")
_TOKEN = re.compile(r"[A-Za-z0-9._+-]{1,64}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_STREAM = "ai-journey-prefix-cache"
_ELEMENT_BYTES = 4
_NS = 10**9


class RadixServeVerificationError(RadixServeError):
    """Raised when a report was read but fails verification."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RadixServeVerificationError(message)


def _same(given: object, rebuilt: object, section: str) -> None:
    _require(
        canonical_json_bytes(given) == canonical_json_bytes(rebuilt),
        f"{section} does not match its rebuild",
    )


def _words(seed: int, label: str, count: int) -> list[int]:
    words: list[int] = []
    block = 0
    while len(words) < count:
        digest = sha256(f"{_STREAM}:{label}:{seed}:{block}".encode("ascii")).digest()
        words.extend(
            int.from_bytes(digest[at : at + 4], "big") for at in range(0, 32, 4)
        )
        block += 1
    return words[:count]


def _ids(seed: int, label: str, count: int, vocab: int) -> list[int]:
    return [word % vocab for word in _words(seed, label, count)]


def _length(seed: int, label: str, bounds: object) -> int:
    low, high = bounds.low, bounds.high
    return low + _words(seed, label, 1)[0] % (high - low + 1)


def _part(seed: int, vocab: int, label: str, bounds: object) -> list[int]:
    return _ids(seed, label, _length(seed, f"{label}-length", bounds), vocab)


class _Request:
    __slots__ = ("request_id", "prompt", "outputs", "after")

    def __init__(self, request_id, prompt, outputs, after):
        self.request_id = request_id
        self.prompt = prompt
        self.outputs = outputs
        self.after = after


def _fixed(config: RadixServeConfig, spec: object) -> list[_Request]:
    seed, vocab = config.workloads.seed, config.model.vocab_size
    name = spec.name
    requests = []
    if name == "shared-system-prompt":
        system = _ids(seed, f"{name}:system", spec.system_tokens, vocab)
        for index in range(spec.requests):
            requests.append(
                _Request(
                    f"system-{index:03d}",
                    system
                    + _part(seed, vocab, f"{name}:user:{index}", spec.user_tokens),
                    _length(seed, f"{name}:output:{index}-length", spec.output_tokens),
                    None,
                )
            )
    elif name == "few-shot":
        templates = []
        for template in range(spec.templates):
            label = f"{name}:template:{template}"
            tokens = _ids(seed, f"{label}:instruction", spec.instruction_tokens, vocab)
            for example in range(spec.examples):
                tokens += _part(
                    seed, vocab, f"{label}:example:{example}", spec.example_tokens
                )
            templates.append(tokens)
        for index in range(spec.requests):
            choice = _words(seed, f"{name}:choice:{index}", 1)[0] % spec.templates
            requests.append(
                _Request(
                    f"shot-{index:03d}",
                    templates[choice]
                    + _part(seed, vocab, f"{name}:query:{index}", spec.query_tokens),
                    _length(seed, f"{name}:output:{index}-length", spec.output_tokens),
                    None,
                )
            )
    else:
        for index in range(spec.requests):
            size = _length(seed, f"control:prompt:{index}-length", spec.prompt_tokens)
            requests.append(
                _Request(
                    f"control-{index:03d}",
                    [index, *_ids(seed, f"control:prompt:{index}", size - 1, vocab)],
                    _length(seed, f"control:output:{index}-length", spec.output_tokens),
                    None,
                )
            )
    return requests


def _chat(config: RadixServeConfig, spec: object, outputs: list) -> list[_Request]:
    seed, vocab = config.workloads.seed, config.model.vocab_size
    name = spec.name
    history = [[] for _ in range(spec.conversations)]
    previous = [None] * spec.conversations
    requests = []
    for turn in range(spec.turns):
        bounds = spec.first_user_tokens if turn == 0 else spec.user_tokens
        for chat in range(spec.conversations):
            index = len(requests)
            _require(index < len(outputs), "the chat needs one output for each turn")
            prompt = history[chat] + _part(
                seed, vocab, f"{name}:user:{chat}:{turn}", bounds
            )
            requests.append(
                _Request(
                    f"chat-{chat:02d}-turn-{turn:02d}",
                    prompt,
                    _length(
                        seed, f"{name}:output:{chat}:{turn}-length", spec.output_tokens
                    ),
                    previous[chat],
                )
            )
            history[chat] = prompt + list(outputs[index])
            previous[chat] = index
    return requests


def _digest(requests: list[_Request]) -> str:
    return sha256(
        canonical_json_bytes(
            [
                {
                    "request_id": request.request_id,
                    "prompt": request.prompt,
                    "output_tokens": request.outputs,
                    "after": request.after,
                }
                for request in requests
            ]
        )
    ).hexdigest()


class _Trie:
    """One node for each cached token, a stamp on each, and LRU leaf removal."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.child: list[dict[int, int]] = [{}]
        self.parent = [-1]
        self.token = [-1]
        self.stamp = [0]
        self.alive = [True]
        self.size = self.clock = self.inserted = self.evicted = 0
        self.heap: list[tuple[int, int]] = []

    def longest(self, tokens: list[int]) -> int:
        node = count = 0
        for token in tokens:
            node = self.child[node].get(token, -1)
            if node < 0:
                break
            count += 1
        return count

    def _leaf(self, node: int) -> None:
        if node and not self.child[node]:
            heapq.heappush(self.heap, (self.stamp[node], node))

    def match(self, tokens: list[int]) -> int:
        self.clock += 1
        node = count = 0
        for token in tokens:
            following = self.child[node].get(token, -1)
            if following < 0:
                break
            node = following
            self.stamp[node] = self.clock
            count += 1
        self._leaf(node)
        return count

    def insert(self, tokens: list[int]) -> None:
        self.clock += 1
        node = 0
        for token in tokens:
            following = self.child[node].get(token, -1)
            if following < 0:
                following = len(self.child)
                self.child.append({})
                self.parent.append(node)
                self.token.append(token)
                self.stamp.append(0)
                self.alive.append(True)
                self.child[node][token] = following
                self.size += 1
                self.inserted += 1
            node = following
            self.stamp[node] = self.clock
        self._leaf(node)
        while self.size > self.capacity:
            stamp, node = heapq.heappop(self.heap)
            if not self.alive[node] or self.child[node] or self.stamp[node] != stamp:
                continue
            self.alive[node] = False
            del self.child[self.parent[node]][self.token[node]]
            self.size -= 1
            self.evicted += 1
            self._leaf(self.parent[node])


def _replay(
    requests: list[_Request], outputs: list, batch: int, mode: str, capacity: int
) -> dict:
    """Run the Day 89 tick rules over the token trie; return the plan facts."""

    count = len(requests)
    trie = None if mode == "no-reuse" else _Trie(capacity)
    waiting, running, finished = list(range(count)), [], set()
    hits, first, last = [0] * count, [-1] * count, [-1] * count
    kinds, prefill, cached = [], [], []
    while waiting or running:
        tick = len(kinds)
        decoded = bool(running)
        ready = [
            index
            for index in waiting
            if requests[index].after is None or requests[index].after in finished
        ]
        if mode == "reuse-lpm":
            ready.sort(key=lambda index: -trie.longest(requests[index].prompt[:-1]))
        chosen = ready[: batch - len(running)]
        _require(decoded or bool(chosen), "a schedule tick has no request")
        work = 0
        for index in chosen:
            if trie is not None:
                hits[index] = trie.match(requests[index].prompt[:-1])
            first[index] = tick
            work += len(requests[index].prompt) - hits[index]
        taken = set(chosen)
        waiting = [index for index in waiting if index not in taken]
        running.extend(chosen)
        done = sorted(
            index
            for index in running
            if tick - first[index] + 1 == requests[index].outputs
        )
        if trie is not None:
            for index in chosen:
                trie.insert(requests[index].prompt)
            for index in done:
                size = requests[index].outputs - 1
                trie.insert(requests[index].prompt + list(outputs[index][:size]))
        for index in done:
            running.remove(index)
            finished.add(index)
            last[index] = tick
        kinds.append(
            "mixed" if chosen and decoded else "prefill" if chosen else "decode"
        )
        prefill.append(work)
        cached.append(0 if trie is None else trie.size)
    return {
        "first": first,
        "last": last,
        "hits": hits,
        "kinds": kinds,
        "prefill": prefill,
        "cached": cached,
        "inserted": 0 if trie is None else trie.inserted,
        "evicted": 0 if trie is None else trie.evicted,
    }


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


def _parameters(config: RadixServeConfig) -> int:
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


def _check_devices(devices: object, config: RadixServeConfig) -> list[str]:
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
        type(devices["cpu_threads"]) is int
        and devices["cpu_threads"] == config.load.cpu_threads,
        "the run must use the declared CPU threads",
    )
    return run


def _workloads(given: object, config: RadixServeConfig) -> list[list[_Request]]:
    """Rebuild each workload from the draws and the reported outputs."""

    specs = config.workloads.workloads
    _require(
        type(given) is list and len(given) == len(specs),
        "one workload record for each declared workload",
    )
    vocab = config.model.vocab_size
    built = []
    for record, spec in zip(given, specs):
        _require(
            type(record) is dict and set(record) == _WORKLOAD_FIELDS,
            "workload fields do not match the schema",
        )
        outputs = record["outputs"]
        _require(
            type(outputs) is list
            and all(
                type(item) is list
                and all(type(token) is int and 0 <= token < vocab for token in item)
                for item in outputs
            ),
            f"{spec.name}: the outputs must be lists of in-vocabulary token ids",
        )
        if spec.name == "multi-turn-chat":
            requests = _chat(config, spec, outputs)
        else:
            requests = _fixed(config, spec)
        _require(
            len(outputs) == len(requests)
            and all(
                len(item) == request.outputs for item, request in zip(outputs, requests)
            ),
            f"{spec.name}: one output of the declared length for each request",
        )
        lead = record["min_lead"]
        _require(
            type(lead) is float and math.isfinite(lead) and lead > 0,
            f"{spec.name}: min_lead must be a finite float above zero",
        )
        _same(
            record,
            {
                "workload": spec.name,
                "requests": len(requests),
                "prompt_tokens": sum(len(request.prompt) for request in requests),
                "output_tokens": sum(request.outputs for request in requests),
                "workload_sha256": _digest(requests),
                "outputs": outputs,
                "outputs_sha256": sha256(canonical_json_bytes(outputs)).hexdigest(),
                "min_lead": lead,
            },
            f"workload {spec.name}",
        )
        built.append(requests)
    return built


def _counts(facts: dict, requests: list[_Request]) -> dict[str, int]:
    hits = sum(facts["hits"])
    computed = sum(facts["prefill"])
    return {
        "ticks": len(facts["kinds"]),
        "prompt_tokens": hits + computed,
        "hit_tokens": hits,
        "computed_prefill_tokens": computed,
        "requests_with_hits": sum(1 for hit in facts["hits"] if hit),
        "inserted_tokens": facts["inserted"],
        "evicted_tokens": facts["evicted"],
        "peak_cached_tokens": max(facts["cached"]),
        "final_cached_tokens": facts["cached"][-1],
    }


def _device_memory(value: object, device: str) -> object:
    if device != "mps":
        _require(value is None, "a CPU side has no allocator readings")
        return None
    _require(
        type(value) is dict
        and set(value) == _DEVICE_MEMORY_FIELDS
        and all(type(item) is int and item > 0 for item in value.values())
        and value["start"] <= value["peak"]
        and value["end"] <= value["peak"],
        "the MPS allocator readings must be positive integers below their peak",
    )
    return value


def _side(
    record: object,
    index: int,
    key: tuple[str, str, str, int],
    config: RadixServeConfig,
    requests: list[_Request],
    facts: dict,
    count: int,
    per_token: int,
) -> tuple[int, list[tuple[int, int]]]:
    """Check one side; return the sum of its pass walls and its TTFT points."""

    device, workload, mode, batch = key
    name = f"{device}-{workload}-{mode}-batch-{batch}"
    _require(type(record) is dict, "a side must be an object")
    passes = record.get("passes")
    repeats = config.load.repeats
    _require(
        type(passes) is list and len(passes) == repeats,
        f"{name}: one pass for each repeat",
    )
    kinds, first, last = facts["kinds"], facts["first"], facts["last"]
    pooled = {"ttft_ns": [], "tpot_ns": [], "e2e_ns": []}
    by_kind = {"prefill": [], "mixed": [], "decode": []}
    walls, points = [], []
    for repeat, item in enumerate(passes):
        _require(
            type(item) is dict and set(item) == _PASS_FIELDS,
            f"{name}: pass fields do not match the schema",
        )
        _require(
            type(item["repeat"]) is int
            and item["repeat"] == repeat
            and type(item["position"]) is int
            and item["position"] == (index - repeat) % count,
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
        for request, start, stop in zip(requests, first, last):
            send = ends[start - 1] if start else 0
            pooled["ttft_ns"].append(ends[start] - send)
            pooled["tpot_ns"].append(
                (ends[stop] - ends[start]) // (request.outputs - 1)
            )
            pooled["e2e_ns"].append(ends[stop] - send)
            points.append((facts["prefill"][start], ticks[start]))
        for kind, value in zip(kinds, ticks):
            by_kind[kind].append(value)
        walls.append(total)
    tokens = sum(request.outputs for request in requests)
    wall = _summary(walls)
    counts = _counts(facts, requests)
    _require(type(record.get("kv")) is dict, f"{name}: kv must be an object")
    rebuilt = {
        "side": name,
        "device": device,
        "workload": workload,
        "mode": mode,
        "slot_kv_bytes": batch * config.slot_tokens * per_token,
        "plan": counts,
        "hit_rate": counts["hit_tokens"] / counts["prompt_tokens"],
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
        "ttft_mean_ns": float(Fraction(sum(y for _, y in points), len(points))),
        "admission_prefill_tokens_mean": float(
            Fraction(sum(x for x, _ in points), len(points))
        ),
        "kv": {
            "full_recompute_bytes": counts["prompt_tokens"] * per_token,
            "computed_bytes": counts["computed_prefill_tokens"] * per_token,
            "reused_bytes": counts["hit_tokens"] * per_token,
            "tree_peak_bytes": counts["peak_cached_tokens"] * per_token,
            "tree_final_bytes": counts["final_cached_tokens"] * per_token,
            "device_allocated_bytes": _device_memory(
                record["kv"].get("device_allocated_bytes"), device
            ),
        },
        "passes": passes,
    }
    _same(record, rebuilt, f"side {name}")
    return sum(walls), points


def _line(points: list[tuple[int, int]]) -> tuple[Fraction, dict[str, object]]:
    count = len(points)
    sx = sum(x for x, _ in points)
    sy = sum(y for _, y in points)
    sxx = sum(x * x for x, _ in points)
    sxy = sum(x * y for x, y in points)
    syy = sum(y * y for _, y in points)
    spread_x, spread_y = count * sxx - sx * sx, count * syy - sy * sy
    _require(count >= 2 and spread_x > 0, "a fit needs two distinct x values")
    cross = count * sxy - sx * sy
    slope = Fraction(cross, spread_x)
    return slope, {
        "points": count,
        "slope_ns_per_token": float(slope),
        "intercept_ns": float((sy - slope * sx) / count),
        "r_squared": float(
            Fraction(cross * cross, spread_x * spread_y)
            if spread_y > 0
            else Fraction(0)
        ),
    }


def _mean(points: list[tuple[int, int]], at: int) -> Fraction:
    return Fraction(sum(point[at] for point in points), len(points))


def _fits(
    config: RadixServeConfig, devices: list[str], points: dict
) -> tuple[list[dict], list[dict]]:
    names = [spec.name for spec in config.workloads.workloads]
    fits, explanations = [], []
    for device in devices:
        for batch in config.load.batch_sizes:
            pooled = []
            for name in names:
                pooled.extend(points[(device, name, "no-reuse", batch)])
            slope, fit = _line(pooled)
            fits.append({"device": device, "batch_size": batch, **fit})
            for name in names:
                base = points[(device, name, "no-reuse", batch)]
                base_x, base_y = _mean(base, 0), _mean(base, 1)
                for mode in MODES[1:]:
                    side = points[(device, name, mode, batch)]
                    side_x, side_y = _mean(side, 0), _mean(side, 1)
                    measured = side_y - base_y
                    predicted = slope * (side_x - base_x)
                    explanations.append(
                        {
                            "device": device,
                            "workload": name,
                            "batch_size": batch,
                            "mode": mode,
                            "baseline_prefill_tokens_mean": float(base_x),
                            "prefill_tokens_mean": float(side_x),
                            "saved_prefill_tokens_mean": float(base_x - side_x),
                            "baseline_ttft_mean_ns": float(base_y),
                            "ttft_mean_ns": float(side_y),
                            "measured_change_ns": float(measured),
                            "predicted_change_ns": float(predicted),
                            "residual_ns": float(measured - predicted),
                        }
                    )
    return fits, explanations


def _summary_section(report: dict, label: str, measured: bool) -> dict:
    rows = []
    for side in report["sides"]:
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
        "checked_sequences": checks["checked_sequences"],
        "mismatched_sequences": checks["mismatched_sequences"],
        "rows": rows,
        "load_average_before": report["host_load"]["before"],
        "load_average_after": report["host_load"]["after"],
    }


def verify_report(
    report: object, *, config: RadixServeConfig | None = None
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
        type(report["schema_version"]) is int
        and report["schema_version"] == REPORT_SCHEMA_VERSION
        and report["kind"] == REPORT_KIND,
        "unsupported report schema or kind",
    )
    measured = _check_labels(report)
    try:
        parsed = parse_config(report["config"])
    except RadixServeError as error:
        raise RadixServeVerificationError(f"the report config: {error}") from error
    _same(report["config"], parsed.to_mapping(), "config")
    _require(
        report["config_sha256"] == parsed.fingerprint(),
        "the config digest does not match the config",
    )
    if config is not None:
        _require(
            isinstance(config, RadixServeConfig)
            and config.fingerprint() == parsed.fingerprint(),
            "the report comes from another config",
        )
    _require(
        report["percentile_method"] == STATISTICS_RULE,
        "the percentile method is not the rule of this lab",
    )
    _same(report["method"], method(), "method")
    _require(
        report["memory_boundary"] == MEMORY_BOUNDARY, "the memory boundary differs"
    )
    _check_environment(report["environment"])
    built = _workloads(report["workloads"], parsed)
    outputs = [record["outputs"] for record in report["workloads"]]
    spec = parsed.model
    per_token = 2 * spec.layer_count * spec.embedding_dim * _ELEMENT_BYTES
    model = report["model"]
    _require(
        type(model) is dict
        and set(model)
        == {"parameter_count", "model_sha256", "dtype", "kv_bytes_per_token"}
        and type(model["model_sha256"]) is str
        and _SHA256.fullmatch(model["model_sha256"]) is not None,
        "model fields do not match the schema",
    )
    _same(
        model,
        {
            "parameter_count": _parameters(parsed),
            "model_sha256": model["model_sha256"],
            "dtype": "float32",
            "kv_bytes_per_token": per_token,
        },
        "model",
    )
    devices = _check_devices(report["devices"], parsed)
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
    names = [item.name for item in parsed.workloads.workloads]
    keys = [
        (device, name, mode, batch)
        for device in devices
        for name in names
        for mode in MODES
        for batch in plan.batch_sizes
    ]
    sizes = {name: len(requests) for name, requests in zip(names, built)}
    runs = plan.warmup + plan.repeats
    _same(
        report["checks"],
        {
            "warmup_passes": plan.warmup * len(keys),
            "timed_passes": plan.repeats * len(keys),
            "checked_passes": runs * len(keys),
            "checked_sequences": sum(sizes[key[1]] * runs for key in keys),
            "mismatched_sequences": 0,
        },
        "checks",
    )
    replays = {
        (name, mode, batch): _replay(
            requests, answers, batch, mode, parsed.cache.capacity_tokens
        )
        for name, requests, answers in zip(names, built, outputs)
        for mode in MODES
        for batch in plan.batch_sizes
    }
    records = report["sides"]
    _require(
        type(records) is list and len(records) == len(keys),
        "one side for each run device, workload, mode and batch size",
    )
    by_name = dict(zip(names, built))
    timed, points = 0, {}
    for index, (record, key) in enumerate(zip(records, keys)):
        wall, found = _side(
            record,
            index,
            key,
            parsed,
            by_name[key[1]],
            replays[key[1:]],
            len(keys),
            per_token,
        )
        timed += wall
        points[key] = found
    fits, explanations = _fits(parsed, devices, points)
    _same(report["fits"], fits, "fits")
    _same(report["explanations"], explanations, "explanations")
    run = report["run"]
    limit = plan.max_runtime_seconds * _NS
    _require(
        type(run) is dict
        and set(run) == {"max_runtime_ns", "elapsed_ns"}
        and type(run["max_runtime_ns"]) is int
        and run["max_runtime_ns"] == limit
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
