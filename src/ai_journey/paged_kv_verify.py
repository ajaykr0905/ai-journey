"""Independent verification of sealed Day 86 reports, on the CPU.

The verifier trusts no number in a report. It checks the field set, the fixed
evidence boundary and the SHA-256 seal, parses the embedded config, and can
bind the report to a config file. Then it recomputes each section with its
own code instead of the lab's:

* every example and every FCFS run on its own block pools, built from dicts
  and plain lists, with its own copy-on-write, swap, recompute and
  preemption rules, and its own read-back of each finished sequence; a run
  must hold as many draws as the requests that it names;
* every request length from its own SHA-256 word stream, with its own
  rejection rule;
* the derivation, the batches and the waste of each row in fractions, with
  closed-form sums over the decode points instead of one visit per point;
* Figure 3 from its own pinned inputs, and the summary from the sections.

Values are compared as JSON with strict types, so true, 1 and 1.0 stay
distinct, and the first field that differs is named. Last, the report must
equal, byte for byte, a fresh build of the lab code from its config. The
seal and the rebuild show internal consistency; they cannot show that vLLM
or a GPU would behave as this model does.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_json_bytes, loads_strict, read_bounded
from .kernel_launch_verify import KernelLaunchVerificationError, _compare
from .paged_kv_blocks import PagedKVError
from .paged_kv_config import PagedKVConfig, parse_config
from .paged_kv_examples import EXAMPLES
from .paged_kv_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    REPORT_KIND,
    SCHEMA_VERSION,
    build_report,
    rule_mapping,
    seal_report,
)

MAX_REPORT_BYTES = 4 * 1024 * 1024
# Pinned here independently of the modules that the build uses.
_RUNS = (("sharegpt-synthetic", 96), ("alpaca-synthetic", 512))
_MODES = ("swap", "recompute")
_KINDS = ("mean", "synthetic")
_STREAM = "day86"
_FIGURE_3 = (("A", 7, 3, 1, 2048), ("B", 3, 2, 1, 512))
_TOKEN_STRIDE = 4096
_PLACES = 6
_GPU, _CPU, _WAITING = "gpu", "cpu", "waiting"
_SHARES = ("used", "reserved", "internal", "external", "free")
_REPORT_FIELDS = {
    "schema_version",
    "kind",
    "config",
    "config_sha256",
    "rules",
    "examples",
    "simulation",
    "derivation",
    "length_sets",
    "waste",
    "figure_3",
    "summary",
    "evidence_boundary",
    DIGEST_FIELD,
}


class PagedKVVerificationError(PagedKVError):
    """Raised when a report does not reproduce from its declared config."""


class _Full(Exception):
    """A free list of the replay holds fewer blocks than an operation needs."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PagedKVVerificationError(message)


def _digest(value: object) -> str:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()


def _ceil(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


def _ratio(value: Fraction) -> dict[str, object]:
    scaled = round(value * 10**_PLACES)
    whole, part = divmod(abs(scaled), 10**_PLACES)
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal": f"{'-' if scaled < 0 else ''}{whole}.{part:0{_PLACES}d}",
    }


# The replay: block pools, tables and groups of its own.


class _Replay:
    """Block pools as dicts of counts and contents, with list free lists."""

    def __init__(self, block_size: int, order: list[int], cpu_blocks: int) -> None:
        self.size = block_size
        self.free = {_GPU: list(order), _CPU: list(range(cpu_blocks))}
        self.count: dict[str, dict[int, int]] = {_GPU: {}, _CPU: {}}
        self.data: dict[str, dict[int, list[int]]] = {_GPU: {}, _CPU: {}}
        self.groups: dict[str, list] = {}
        self.seqs: dict[str, list] = {}
        self.kept: dict[str, list[int]] = {}

    def take(self, device: str) -> int:
        if not self.free[device]:
            raise _Full(device)
        block = self.free[device].pop(0)
        self.count[device][block] = 1
        self.data[device][block] = []
        return block

    def drop(self, device: str, block: int) -> bool:
        self.count[device][block] -= 1
        if self.count[device][block]:
            return False
        del self.count[device][block]
        del self.data[device][block]
        self.free[device].append(block)
        return True

    def fill(self, tokens: list[int]) -> list[int]:
        if _ceil(len(tokens), self.size) > len(self.free[_GPU]):
            raise _Full(_GPU)
        blocks = []
        for start in range(0, len(tokens), self.size):
            block = self.take(_GPU)
            self.data[_GPU][block] = list(tokens[start : start + self.size])
            blocks.append(block)
        return blocks

    def read(self, name: str) -> list[int]:
        group = self.seqs[name][0]
        where = self.groups[group][0]
        if where == _WAITING:
            return list(self.kept[name])
        values: list[int] = []
        for block in self.seqs[name][1]:
            values += self.data[where][block]
        return values

    def admit(self, group: str, tokens: list[int], names: list[str]) -> list[int]:
        blocks = self.fill(tokens)
        for block in blocks:
            self.count[_GPU][block] = len(names)
        self.groups[group] = [_GPU, list(names)]
        for name in names:
            self.seqs[name] = [group, list(blocks), len(tokens)]
        return blocks

    def append(self, name: str, token: int) -> dict[str, object]:
        record = self.seqs[name]
        blocks, length = record[1], record[2]
        allocated = copied = None
        if length % self.size == 0:
            target = self.take(_GPU)
            blocks.append(target)
            allocated = target
        else:
            target = blocks[-1]
            if self.count[_GPU][target] > 1:
                copy = self.take(_GPU)
                self.data[_GPU][copy] = list(self.data[_GPU][target])
                self.count[_GPU][target] -= 1
                blocks[-1] = copy
                allocated, copied, target = copy, target, copy
        self.data[_GPU][target].append(token)
        record[2] = length + 1
        return {
            "sequence": name,
            "position": length,
            "physical": target,
            "allocated": allocated,
            "copied_from": copied,
        }

    def fork(self, parent: str, child: str) -> list:
        group, blocks, length = self.seqs[parent]
        for block in blocks:
            self.count[_GPU][block] += 1
        self.seqs[child] = [group, list(blocks), length]
        self.groups[group][1].append(child)
        return []

    def free_sequence(self, name: str) -> list[int]:
        group, blocks, _ = self.seqs.pop(name)
        where = self.groups[group][0]
        freed = []
        if where == _WAITING:
            del self.kept[name]
        else:
            freed = [block for block in blocks if self.drop(where, block)]
        self.groups[group][1].remove(name)
        if not self.groups[group][1]:
            del self.groups[group]
        return freed

    def distinct(self, group: str) -> list[int]:
        seen: list[int] = []
        for name in self.groups[group][1]:
            for block in self.seqs[name][1]:
                if block not in seen:
                    seen.append(block)
        return seen

    def move(self, group: str, source: str, target: str) -> list[list[int]]:
        blocks = self.distinct(group)
        if len(blocks) > len(self.free[target]):
            raise _Full(target)
        pairs = {}
        for block in blocks:
            moved = self.take(target)
            self.count[target][moved] = self.count[source].pop(block)
            self.data[target][moved] = self.data[source].pop(block)
            self.free[source].append(block)
            pairs[block] = moved
        for name in self.groups[group][1]:
            self.seqs[name][1] = [pairs[block] for block in self.seqs[name][1]]
        self.groups[group][0] = target
        return [[block, moved] for block, moved in pairs.items()]

    def evict(self, group: str) -> list[int]:
        (name,) = self.groups[group][1]
        self.kept[name] = self.read(name)
        freed = [block for block in self.seqs[name][1] if self.drop(_GPU, block)]
        self.seqs[name][1] = []
        self.groups[group][0] = _WAITING
        return freed

    def restore(self, group: str) -> list[int]:
        (name,) = self.groups[group][1]
        blocks = self.fill(self.kept[name])
        del self.kept[name]
        self.seqs[name][1] = blocks
        self.groups[group][0] = _GPU
        return blocks

    def tables(self) -> list[dict[str, object]]:
        rows = []
        for group, (where, names) in self.groups.items():
            for name in names:
                blocks = [] if where == _WAITING else self.seqs[name][1]
                rows.append(
                    {
                        "sequence": name,
                        "group": group,
                        "location": where,
                        "tokens": self.seqs[name][2],
                        "entries": [
                            {
                                "logical": index,
                                "physical": block,
                                "filled": len(self.data[where][block]),
                            }
                            for index, block in enumerate(blocks)
                        ],
                    }
                )
        return rows

    def need(self, group: str) -> int:
        need = 0
        sharers: dict[int, int] = {}
        for name in self.groups[group][1]:
            blocks, length = self.seqs[name][1], self.seqs[name][2]
            if length % self.size == 0:
                need += 1
            else:
                sharers[blocks[-1]] = sharers.get(blocks[-1], 0) + 1
        return need + sum(count - 1 for count in sharers.values())

    def used(self, device: str) -> int:
        return len(self.count[device])


def _expected_example(item) -> dict[str, object]:
    pool = item.pool
    vocabulary = list(dict.fromkeys(w for op in item.operations for w in op.words))
    index = {word: number for number, word in enumerate(vocabulary)}
    replay = _Replay(pool.block_size, list(pool.order()), pool.cpu_blocks)
    steps = []
    for number, operation in enumerate(item.operations):
        kind, target = operation.kind, operation.target
        if kind == "admit":
            result = replay.admit(
                target, [index[w] for w in operation.words], list(operation.names)
            )
        elif kind == "append":
            result = replay.append(target, index[operation.words[0]])
        elif kind == "fork":
            result = replay.fork(target, operation.names[0])
        elif kind == "free":
            result = replay.free_sequence(target)
        elif kind == "swap_out":
            result = replay.move(target, _GPU, _CPU)
        elif kind == "swap_in":
            result = replay.move(target, _CPU, _GPU)
        elif kind == "evict":
            result = replay.evict(target)
        else:
            result = replay.restore(target)
        steps.append(
            {
                "step": number,
                "operation": {
                    "kind": kind,
                    "target": target,
                    "words": list(operation.words),
                    "names": list(operation.names),
                },
                "result": result,
                "free_list": list(replay.free[_GPU]),
                "cpu_free_list": list(replay.free[_CPU]),
                "tables": replay.tables(),
            }
        )
    used = unshared = 0
    for group, (where, names) in replay.groups.items():
        if where != _WAITING:
            used += len(replay.distinct(group))
            unshared += sum(len(replay.seqs[name][1]) for name in names)
    return {
        "name": item.name,
        "figure": item.figure,
        "pool": {
            "block_size": pool.block_size,
            "gpu_blocks": pool.gpu_blocks,
            "cpu_blocks": pool.cpu_blocks,
            "free_order": list(pool.order()),
        },
        "vocabulary": vocabulary,
        "steps": steps,
        "final": {
            "refcounts": [
                {"block": block, "refcount": replay.count[_GPU][block]}
                for block in sorted(replay.count[_GPU])
            ],
            "words": {
                name: [vocabulary[token] for token in replay.read(name)]
                for group in replay.groups
                for name in replay.groups[group][1]
            },
            "sharing": {"used_blocks": used, "unshared_blocks": unshared},
        },
    }


# The FCFS rules, run again on the replay pools.


def _run(
    block_size: int,
    gpu_blocks: int,
    cpu_blocks: int,
    shapes: list[tuple[int, int]],
    mode: str,
) -> dict[str, object]:
    replay = _Replay(block_size, list(range(gpu_blocks)), cpu_blocks)
    prompts, outputs = {}, {}
    for index, (prompt, output) in enumerate(shapes):
        base = index * _TOKEN_STRIDE
        prompts[f"r{index}"] = list(range(base, base + prompt))
        outputs[f"r{index}.0"] = list(range(base + prompt, base + prompt + output))
    rank = {f"r{index}": index for index in range(len(shapes))}
    waiting = list(rank)
    running: list[str] = []
    swapped: list[str] = []
    position = dict.fromkeys(outputs, 0)
    total = dict.fromkeys(
        (
            "verified_sequences",
            "admissions",
            "swap_outs",
            "swap_ins",
            "recomputes",
            "swapped_out_blocks",
            "swapped_in_blocks",
            "recomputed_tokens",
            "appended_tokens",
            "allocations",
            "copies",
            "peak_gpu_blocks",
            "peak_cpu_blocks",
            "filled_slot_steps",
            "allocated_slot_steps",
        ),
        0,
    )

    def observe() -> None:
        total["peak_gpu_blocks"] = max(total["peak_gpu_blocks"], replay.used(_GPU))
        total["peak_cpu_blocks"] = max(total["peak_cpu_blocks"], replay.used(_CPU))

    def place(queue: list[str], group: str) -> None:
        queue.append(group)
        queue.sort(key=rank.__getitem__)

    def preempt(group: str) -> None:
        running.remove(group)
        if mode == "recompute" and len(replay.groups[group][1]) == 1:
            replay.evict(group)
            place(waiting, group)
            total["recomputes"] += 1
            return
        try:
            pairs = replay.move(group, _GPU, _CPU)
        except _Full as error:
            raise PagedKVVerificationError(
                "the replay ran out of CPU blocks"
            ) from error
        observe()
        place(swapped, group)
        total["swap_outs"] += 1
        total["swapped_out_blocks"] += len(pairs)

    steps = 0
    while waiting or running or swapped:
        preempted = False
        for group in list(running):
            if group not in running:
                continue
            need = replay.need(group)
            while need > len(replay.free[_GPU]):
                preempt(running[-1])
                preempted = True
                if group not in running:
                    break
            if group not in running:
                continue
            names = list(replay.groups[group][1])
            for name in names:
                result = replay.append(name, outputs[name][position[name]])
                position[name] += 1
                total["allocations"] += result["allocated"] is not None
                total["copies"] += result["copied_from"] is not None
            observe()
            total["appended_tokens"] += len(names)
            for name in names:
                if position[name] == len(outputs[name]):
                    _require(
                        replay.read(name) == prompts[group] + outputs[name],
                        f"the replay read back other tokens for {name}",
                    )
                    total["verified_sequences"] += 1
                    replay.free_sequence(name)
            if group not in replay.groups:
                running.remove(group)
        if not preempted:
            while swapped:
                group = swapped[0]
                need = len(replay.distinct(group)) + len(replay.groups[group][1])
                if need > len(replay.free[_GPU]):
                    break
                total["swapped_in_blocks"] += len(replay.move(group, _CPU, _GPU))
                total["swap_ins"] += 1
                observe()
                place(running, swapped.pop(0))
            while not swapped and waiting:
                group = waiting[0]
                if group in replay.groups:
                    (name,) = replay.groups[group][1]
                    blocks = _ceil(len(replay.kept[name]), block_size)
                else:
                    blocks = _ceil(len(prompts[group]), block_size)
                if blocks + 1 > len(replay.free[_GPU]):
                    break
                waiting.pop(0)
                if group in replay.groups:
                    total["recomputed_tokens"] += len(replay.kept[name])
                    replay.restore(group)
                else:
                    replay.admit(group, prompts[group], [f"{group}.0"])
                    total["admissions"] += 1
                observe()
                place(running, group)
        total["filled_slot_steps"] += sum(
            len(tokens) for tokens in replay.data[_GPU].values()
        )
        total["allocated_slot_steps"] += replay.used(_GPU) * block_size
        steps += 1
        _require(steps <= 1 << 20, "the replay did not finish")
    return {
        "mode": mode,
        "steps": steps,
        "requests": len(shapes),
        "sequences": len(shapes),
        **total,
    }


# Lengths from the stream of the verifier.


def _draws(label: str, seed: int, high: int, count: int) -> list[int]:
    span = high
    limit = (1 << 64) // span * span
    values: list[int] = []
    counter = 0
    while len(values) < count:
        digest = sha256(f"{_STREAM}:{label}:{seed}:{counter}".encode()).digest()
        for start in (0, 8, 16, 24):
            word = int.from_bytes(digest[start : start + 8], "big")
            if word < limit and len(values) < count:
                values.append(1 + word % span)
        counter += 1
    return values


def _length_sets(raw: Mapping[str, object]) -> list[tuple[str, list[tuple[int, int]]]]:
    seed = raw["synthetic"]["seed"]
    count = raw["synthetic"]["requests"]
    sets = []
    for workload in raw["workloads"]:
        key = workload["key"]
        prompt = round(Fraction(workload["mean_prompt_tokens"]["value"]))
        output = round(Fraction(workload["mean_output_tokens"]["value"]))
        sets.append((f"{key}-mean", [(prompt, output)] * count))
        prompts = _draws(f"{key}:prompt", seed, 2 * prompt - 1, count)
        outputs = _draws(f"{key}:output", seed, 2 * output - 1, count)
        sets.append((f"{key}-synthetic", list(zip(prompts, outputs))))
    return sets


def _pairs_digest(shapes: list[tuple[int, int]]) -> str:
    pairs = [[prompt, output] for prompt, output in shapes]
    return sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def _stats(values: list[int]) -> dict[str, object]:
    return {
        "min": min(values),
        "max": max(values),
        "mean": _ratio(Fraction(sum(values), len(values))),
    }


def _expected_length_set(key: str, shapes: list[tuple[int, int]]) -> dict[str, object]:
    workload, _, kind = key.partition("-")
    return {
        "key": key,
        "workload": workload,
        "kind": kind,
        "requests": len(shapes),
        "prompt_tokens": _stats([prompt for prompt, _ in shapes]),
        "output_tokens": _stats([output for _, output in shapes]),
        "final_tokens": _stats([prompt + output for prompt, output in shapes]),
        "lengths_sha256": _pairs_digest(shapes),
    }


# The waste model in closed form.


def _per_token(raw: Mapping[str, object]) -> int:
    model = raw["model"]
    hidden = model["hidden_size"]["value"]
    heads = model["attention_heads"]["value"]
    return (
        2
        * model["layers"]["value"]
        * heads
        * (hidden // heads)
        * model["bytes_per_element"]["value"]
    )


def _budget(raw: Mapping[str, object]) -> int:
    return raw["server"]["kv_cache_gb"]["value"] << 30


def _schemes(raw: Mapping[str, object]) -> list[tuple[str, int]]:
    maximum = raw["model"]["max_sequence_tokens"]["value"]
    return [("contiguous", maximum)] + [("paged", size) for size in raw["block_sizes"]]


def _lifetime(kind: str, unit: int, prompt: int, output: int) -> tuple[int, ...]:
    """Sum (used, reserved, internal) over the o + 1 decode points in closed form."""

    final = prompt + output
    points = output + 1
    used = (prompt + final) * points // 2
    if kind == "contiguous":
        return used, output * points // 2, (unit - final) * points

    def ceil_sum(x: int) -> int:
        q, r = divmod(x, unit)
        return unit * q * (q + 1) // 2 + r * (q + 1)

    allocated = unit * (ceil_sum(final) - ceil_sum(prompt - 1))
    last = _ceil(final, unit)
    internal = (final - max(prompt, (last - 1) * unit + 1) + 1) * (last * unit - final)
    return used, allocated - used - internal, internal


def _expected_row(
    raw: Mapping[str, object],
    key: str,
    shapes: list[tuple[int, int]],
    kind: str,
    unit: int,
) -> dict[str, object]:
    per_token = _per_token(raw)
    budget = _budget(raw)
    unit_bytes = unit * per_token
    units = budget // unit_bytes
    batch = taken = 0
    for prompt, output in shapes:
        need = _ceil(prompt + output, unit)
        if taken + need > units:
            break
        taken += need
        batch += 1
    _require(batch > 0, f"no request of {key} fits {kind}-{unit}")
    sums = [Fraction(0)] * 3
    for prompt, output in shapes[:batch]:
        lifetime = _lifetime(kind, unit, prompt, output)
        sums = [
            total + Fraction(value, output + 1) for total, value in zip(sums, lifetime)
        ]
    used, reserved, internal = (value * per_token for value in sums)
    external = Fraction(budget - units * unit_bytes)
    values = {
        "used": used,
        "reserved": reserved,
        "internal": internal,
        "external": external,
        "free": budget - used - reserved - internal - external,
    }
    finals = [prompt + output for prompt, output in shapes[:batch]]
    slots = sum(_ceil(final, unit) * unit for final in finals)
    return {
        "set": key,
        "scheme": f"{kind}-{unit}",
        "kind": kind,
        "unit_tokens": unit,
        "unit_bytes": unit_bytes,
        "units": units,
        "batch": batch,
        "limited_by": "memory" if batch < len(shapes) else "requests",
        "final": {
            "allocated_bytes": slots * per_token,
            "used_bytes": sum(finals) * per_token,
            "internal_bytes": (slots - sum(finals)) * per_token,
        },
        "average_bytes": {name: _ratio(value) for name, value in values.items()},
        "shares": {name: _ratio(value / budget) for name, value in values.items()},
    }


def _expected_derivation(raw: Mapping[str, object]) -> dict[str, object]:
    model = raw["model"]
    per_token = _per_token(raw)
    budget = _budget(raw)
    maximum = model["max_sequence_tokens"]["value"]
    hidden = model["hidden_size"]["value"]
    heads = model["attention_heads"]["value"]
    slots = budget // per_token
    return {
        "model": model["name"],
        "kv_bytes_per_token": {
            "keys_and_values": 2,
            "layers": model["layers"]["value"],
            "attention_heads": heads,
            "head_dim": hidden // heads,
            "hidden_size": hidden,
            "bytes_per_element": model["bytes_per_element"]["value"],
            "bytes": per_token,
            "kib": _ratio(Fraction(per_token, 1024)),
        },
        "max_request": {
            "tokens": maximum,
            "bytes": maximum * per_token,
            "gib": _ratio(Fraction(maximum * per_token, 1 << 30)),
        },
        "budget": {
            "gpu": raw["server"]["gpu"],
            "kv_cache_gib": raw["server"]["kv_cache_gb"]["value"],
            "bytes": budget,
            "slots": slots,
            "slot_tail_bytes": budget - slots * per_token,
        },
        "units": [
            {
                "scheme": f"{kind}-{unit}",
                "unit_tokens": unit,
                "unit_bytes": unit * per_token,
                "units": budget // (unit * per_token),
                "external_bytes": budget % (unit * per_token),
            }
            for kind, unit in _schemes(raw)
        ],
    }


def _expected_figure_3() -> list[dict[str, object]]:
    rows = []
    for name, prompt, output, generated, chunk in _FIGURE_3:
        used = prompt + generated
        reserved = output - generated
        internal = chunk - prompt - output
        rows.append(
            {
                "request": name,
                "prompt_tokens": prompt,
                "output_tokens": output,
                "generated_tokens": generated,
                "chunk_tokens": chunk,
                "used": used,
                "reserved": reserved,
                "internal": internal,
                "allocated": used + reserved + internal,
            }
        )
    return rows


def _expected_simulation(
    raw: Mapping[str, object], sets: dict[str, list[tuple[int, int]]]
) -> dict[str, object]:
    block_size = raw["default_block_size"]["value"]
    blocks = _budget(raw) // (block_size * _per_token(raw))
    runs = []
    for key, count in _RUNS:
        # A run names its number of requests, so it must hold that many draws.
        _require(
            len(sets[key]) >= count,
            f"simulation needs {count} {key} requests and the config draws "
            f"{len(sets[key])}",
        )
        shapes = sets[key][:count]
        for mode in _MODES:
            summary = _run(block_size, blocks, blocks, shapes, mode)
            runs.append(
                {
                    "set": key,
                    "requests": count,
                    "mode": mode,
                    "lengths_sha256": _pairs_digest(shapes),
                    "summary": summary,
                    "slot_utilization": _ratio(
                        Fraction(
                            summary["filled_slot_steps"],
                            summary["allocated_slot_steps"],
                        )
                    ),
                }
            )
    return {
        "block_size": block_size,
        "gpu_blocks": blocks,
        "cpu_blocks": blocks,
        "arrival_step": 0,
        "runs": runs,
    }


def _expected_summary(
    examples: list[Mapping[str, object]],
    simulation: Mapping[str, object],
    waste: list[Mapping[str, object]],
    steps: Mapping[str, object],
) -> dict[str, object]:
    runs = simulation["runs"]
    batches: dict[str, dict[str, int]] = {}
    for row in waste:
        batches.setdefault(row["set"], {})[row["scheme"]] = row["batch"]
    return {
        "examples": len(examples),
        "example_steps": sum(len(item["steps"]) for item in examples),
        "kv_bytes_per_token": steps["kv_bytes_per_token"]["bytes"],
        "kv_slots": steps["budget"]["slots"],
        "batches": batches,
        "simulated_runs": len(runs),
        "simulated_requests": sum(run["requests"] for run in runs),
        "verified_sequences": sum(run["summary"]["verified_sequences"] for run in runs),
        "preemptions": sum(
            run["summary"]["swap_outs"] + run["summary"]["recomputes"] for run in runs
        ),
        "peak_cpu_blocks": max(run["summary"]["peak_cpu_blocks"] for run in runs),
    }


def _verify(
    report: Mapping[str, object], config: PagedKVConfig | None
) -> PagedKVConfig:
    _require(
        type(report["schema_version"]) is int
        and report["schema_version"] == SCHEMA_VERSION,
        "unsupported report schema_version",
    )
    _require(report["kind"] == REPORT_KIND, f"report kind is not {REPORT_KIND}")
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    _require(
        report[DIGEST_FIELD] == _digest(unsigned),
        "report digest does not match its content",
    )
    _compare(dict(EVIDENCE_BOUNDARY), report["evidence_boundary"], "evidence_boundary")
    try:
        embedded = parse_config(report["config"])
    except (PagedKVError, TypeError) as error:
        raise PagedKVVerificationError(
            f"embedded config is invalid: {error}"
        ) from error
    _compare(embedded.to_mapping(), report["config"], "config")
    if config is not None:
        # Canonical JSON sorts the source table, so compare canonical mappings.
        _require(
            _digest(config.to_mapping()) == _digest(embedded.to_mapping()),
            "report was not built from this config",
        )
    _require(
        report["config_sha256"] == _digest(report["config"]),
        "config_sha256 does not match the config",
    )
    _compare(rule_mapping(), report["rules"], "rules")
    raw = report["config"]
    examples = [_expected_example(item) for item in EXAMPLES]
    _compare(examples, report["examples"], "examples")
    steps = _expected_derivation(raw)
    _compare(steps, report["derivation"], "derivation")
    sets = _length_sets(raw)
    _compare(
        [_expected_length_set(key, shapes) for key, shapes in sets],
        report["length_sets"],
        "length_sets",
    )
    waste = [
        _expected_row(raw, key, shapes, kind, unit)
        for key, shapes in sets
        for kind, unit in _schemes(raw)
    ]
    _compare(waste, report["waste"], "waste")
    _compare(_expected_figure_3(), report["figure_3"], "figure_3")
    simulation = _expected_simulation(raw, dict(sets))
    _compare(simulation, report["simulation"], "simulation")
    _compare(
        _expected_summary(examples, simulation, waste, steps),
        report["summary"],
        "summary",
    )
    rebuilt = seal_report(build_report(embedded))
    _require(
        canonical_json_bytes(rebuilt) == canonical_json_bytes(dict(report)),
        "report differs from a fresh build of its config",
    )
    return embedded


def verify_report(
    report: object, *, config: PagedKVConfig | None = None
) -> PagedKVConfig:
    """Return the report's config only if every field reproduces."""

    if config is not None and type(config) is not PagedKVConfig:
        raise TypeError("config must be PagedKVConfig")
    if not isinstance(report, Mapping) or set(report) != _REPORT_FIELDS:
        raise PagedKVVerificationError("report fields do not match the schema")
    try:
        return _verify(report, config)
    except KernelLaunchVerificationError as error:
        raise PagedKVVerificationError(str(error)) from error
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
        if isinstance(error, PagedKVVerificationError):
            raise
        raise PagedKVVerificationError(
            f"report does not have the shape of a Day 86 report: {error!r}"
        ) from error


def load_report(
    path: Path, *, config: PagedKVConfig | None = None
) -> dict[str, object]:
    """Load canonical report bytes and verify every field.

    A file that cannot be read raises ``PagedKVError``. A file that was read
    but is not a canonical, reproducible report raises
    ``PagedKVVerificationError``.
    """

    try:
        payload = read_bounded(path, limit=MAX_REPORT_BYTES, label="report")
    except KernelLaunchError as error:
        raise PagedKVError(str(error)) from error
    try:
        report = loads_strict(payload, label="report")
    except KernelLaunchError as error:
        raise PagedKVVerificationError(str(error)) from error
    _require(type(report) is dict, "report must be a JSON object")
    _require(
        payload == canonical_json_bytes(report) + b"\n",
        "report bytes are not canonical JSON",
    )
    verify_report(report, config=config)
    return report
