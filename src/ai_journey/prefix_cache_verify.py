"""Independent verification of sealed Day 87 reports, on the CPU.

The verifier trusts no number in a report. It checks the field set, the
fixed evidence boundary and the SHA-256 seal, parses the embedded config,
checks each embedded reference against the digest that the config pins, and
can bind the report to a config file and the files that it references. Then
it recomputes each section with its own code instead of the lab's:

* every token stream from SHA-256 counter blocks, with the labels pinned
  here, and every request of the three workloads from those streams;
* every KV stand-in and content digest with ``hashlib`` alone;
* the prefix cache with plain lists, where a block's key is an integer that
  interns the pair (parent key, block tokens). The check needs no hash of
  its own, so a wrong chain in the lab's SHA-256 keys would show up here as
  other hits, other evictions or other peaks;
* the design page example on that cache, and every grid run;
* every number of the disaggregation table in fractions, from the raw
  values of the three embedded configs, with its own decimal rounding.

JSON types are compared strictly: an integer never matches a bool or a
float. The first field that differs is named. Last, the report must equal,
byte for byte, a fresh build of the lab code from its config and references.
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
from .prefix_cache_blocks import PrefixCacheError
from .prefix_cache_config import PrefixCacheConfig, parse_config
from .prefix_cache_report import (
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
_LABEL = "ai-journey-prefix-cache"
_PLACES = 6
_GIGA = 10**9
_ROLES = ("model_plan", "devices", "links")
_WORKLOADS = ("shared-system-prompt", "multi-turn-chat", "few-shot")
_LINKS = ("nvlink", "infiniband")
_VERDICTS = ("disaggregate", "link-bound", "colocate")
_DESIGN_SIZE = 4
_DESIGN_BLOCKS = 10
_DESIGN = (
    (1, "admit", "r0", tuple(range(101, 116)), 0, True),
    (2, "decode", "r0", (116, 117), 0, True),
    (3, "admit", "r1", tuple(range(101, 111)) + tuple(range(201, 205)), 0, True),
    (4, "finish", "r0", (), 0, True),
    (5, "finish", "r1", (), 0, True),
    (6, "admit", "r2", tuple(range(101, 113)) + tuple(range(301, 318)), 0, True),
    (7, "finish", "r2", (), 0, False),
    (8, "evict", None, (), 2, False),
)
_REPORT_FIELDS = {
    "schema_version",
    "kind",
    "config",
    "config_sha256",
    "references",
    "rules",
    "lifecycle_example",
    "cache",
    "disaggregation",
    "summary",
    "evidence_boundary",
    DIGEST_FIELD,
}


class PrefixCacheVerificationError(PrefixCacheError):
    """Raised when a report does not reproduce from its declared config."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PrefixCacheVerificationError(message)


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


def _decimal(value: Fraction) -> str:
    scaled = round(value * 10**_PLACES)
    whole, part = divmod(abs(scaled), 10**_PLACES)
    return f"{'-' if scaled < 0 else ''}{whole}.{part:0{_PLACES}d}"


def _ratio(value: Fraction) -> dict[str, object]:
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal": _decimal(value),
    }


# Token streams and requests, from the documented labels.


def _words(seed: int, label: str, count: int) -> list[int]:
    words: list[int] = []
    counter = 0
    while len(words) < count:
        text = f"{_LABEL}:{label}:{seed}:{counter}"
        block = sha256(text.encode("ascii")).digest()
        words.extend(int.from_bytes(block[i : i + 4], "big") for i in range(0, 32, 4))
        counter += 1
    return words[:count]


def _draw(seed: int, vocab: int, label: str, span: list[int]) -> tuple[int, ...]:
    low, high = span
    count = low + _words(seed, f"{label}-length", 1)[0] % (high - low + 1)
    return tuple(word % vocab for word in _words(seed, label, count))


def _fixed(seed: int, vocab: int, label: str, count: int) -> tuple[int, ...]:
    return tuple(word % vocab for word in _words(seed, label, count))


def _requests(cache: Mapping) -> dict[str, list[tuple]]:
    seed, vocab = cache["seed"], cache["vocab_size"]
    shared = cache["workloads"]["shared-system-prompt"]
    system = _fixed(seed, vocab, "shared-system-prompt:system", shared["system_tokens"])
    first = [
        (
            f"system-{i:03d}",
            system
            + _draw(
                seed, vocab, f"shared-system-prompt:user:{i}", shared["user_tokens"]
            ),
            _draw(
                seed, vocab, f"shared-system-prompt:output:{i}", shared["output_tokens"]
            ),
            None,
        )
        for i in range(shared["requests"])
    ]
    chat = cache["workloads"]["multi-turn-chat"]
    rows: list[list[tuple]] = [[] for _ in range(chat["turns"])]
    for talk in range(chat["conversations"]):
        history: tuple[int, ...] = ()
        after = None
        for turn in range(chat["turns"]):
            span = chat["first_user_tokens"] if turn == 0 else chat["user_tokens"]
            user = _draw(seed, vocab, f"multi-turn-chat:user:{talk}:{turn}", span)
            output = _draw(
                seed,
                vocab,
                f"multi-turn-chat:output:{talk}:{turn}",
                chat["output_tokens"],
            )
            name = f"chat-{talk:02d}-turn-{turn:02d}"
            rows[turn].append((name, history + user, output, after))
            history += user + output
            after = name
    shots = cache["workloads"]["few-shot"]
    templates = []
    for k in range(shots["templates"]):
        label = f"few-shot:template:{k}"
        tokens = _fixed(
            seed, vocab, f"{label}:instruction", shots["instruction_tokens"]
        )
        for e in range(shots["examples"]):
            tokens += _draw(
                seed, vocab, f"{label}:example:{e}", shots["example_tokens"]
            )
        templates.append(tokens)
    third = []
    for i in range(shots["requests"]):
        pick = _words(seed, f"few-shot:choice:{i}", 1)[0] % shots["templates"]
        third.append(
            (
                f"shot-{i:03d}",
                templates[pick]
                + _draw(seed, vocab, f"few-shot:query:{i}", shots["query_tokens"]),
                _draw(seed, vocab, f"few-shot:output:{i}", shots["output_tokens"]),
                None,
            )
        )
    return {
        "shared-system-prompt": first,
        "multi-turn-chat": [item for row in rows for item in row],
        "few-shot": third,
    }


def _cold(requests: list[tuple]) -> str:
    parts = []
    for _, prompt, output, _ in requests:
        previous = b""
        content = sha256()
        for token in prompt + output:
            previous = sha256(previous + token.to_bytes(4, "big")).digest()[:16]
            content.update(previous)
        parts.append(content.digest())
    return sha256(b"".join(parts)).hexdigest()


# The prefix cache, with interned integer keys and list queues.


class _Cache:
    def __init__(self, blocks: int, size: int, names: dict) -> None:
        self.size = size
        self.names = names
        self.refs = [0] * blocks
        self.key: list[int | None] = [None] * blocks
        self.queue = list(range(blocks))
        self.holders: dict[int, list[int]] = {}
        self.tables: dict[str, list[int]] = {}
        self.chains: dict[str, list[int]] = {}
        self.tokens: dict[str, list[int]] = {}
        self.used = self.peak = self.evictions = self.duplicates = 0
        self.logical = self.peak_logical = 0
        self.requests = self.queries = self.hits = self.decoded = 0

    def intern(self, parent: int, tokens: tuple[int, ...]) -> int:
        return self.names.setdefault((parent, tokens), len(self.names))

    def chain(self, tokens: tuple[int, ...]) -> list[int]:
        keys, parent = [], -1
        for start in range(0, len(tokens) - self.size + 1, self.size):
            parent = self.intern(parent, tokens[start : start + self.size])
            keys.append(parent)
        return keys

    def plan(self, chain: list[int], length: int) -> tuple[list[int], int, int]:
        hits = []
        for key in chain[: (length - 1) // self.size]:
            holders = self.holders.get(key)
            if not holders:
                break
            hits.append(holders[0])
        new = -(-length // self.size) - len(hits)
        return hits, new, sum(1 for block in hits if self.refs[block] == 0)

    def _drop(self, block: int) -> None:
        holders = self.holders[self.key[block]]
        holders.remove(block)
        if not holders:
            del self.holders[self.key[block]]
        self.key[block] = None
        self.evictions += 1

    def _pop(self) -> tuple[int, list[int]]:
        block = self.queue.pop(0)
        evicted = []
        if self.key[block] is not None:
            self._drop(block)
            evicted.append(block)
        self.refs[block] = 1
        self.used += 1
        self.peak = max(self.peak, self.used)
        return block, evicted

    def _name(self, block: int, key: int) -> None:
        holders = self.holders.setdefault(key, [])
        if holders:
            self.duplicates += 1
        holders.append(block)
        self.key[block] = key

    def admit(self, name: str, prompt: tuple[int, ...], chain: list[int]) -> dict:
        hits, new, _ = self.plan(chain, len(prompt))
        for block in hits:
            if self.refs[block] == 0:
                self.queue.remove(block)
                self.used += 1
            self.refs[block] += 1
        self.peak = max(self.peak, self.used)
        fresh, evicted = [], []
        for _ in range(new):
            block, gone = self._pop()
            fresh.append(block)
            evicted += gone
        table = hits + fresh
        full = len(prompt) // self.size
        for index in range(len(hits), full):
            self._name(table[index], chain[index])
        self.tables[name] = table
        self.chains[name] = list(chain[:full])
        self.tokens[name] = list(prompt)
        self.requests += 1
        self.queries += len(prompt)
        self.hits += len(hits) * self.size
        self.logical += len(table)
        self.peak_logical = max(self.peak_logical, self.logical)
        return {
            "hits": hits,
            "fresh": fresh,
            "evicted": evicted,
            "cached": table[len(hits) : full],
        }

    def decode(self, name: str, token: int) -> dict:
        tokens, table = self.tokens[name], self.tables[name]
        allocated = len(tokens) % self.size == 0
        evicted: list[int] = []
        if allocated:
            block, evicted = self._pop()
            table.append(block)
            self.logical += 1
            self.peak_logical = max(self.peak_logical, self.logical)
        tokens.append(token)
        cached = len(tokens) % self.size == 0
        if cached:
            chain = self.chains[name]
            key = self.intern(chain[-1] if chain else -1, tuple(tokens[-self.size :]))
            chain.append(key)
            self._name(table[-1], key)
        self.decoded += 1
        return {
            "block": table[-1],
            "allocated": allocated,
            "evicted": evicted,
            "cached": cached,
        }

    def finish(self, name: str) -> dict:
        table = self.tables.pop(name)
        del self.tokens[name], self.chains[name]
        order, freed = table[::-1], []
        for block in order:
            self.refs[block] -= 1
            if self.refs[block] == 0:
                self.queue.append(block)
                self.used -= 1
                freed.append(block)
        self.logical -= len(table)
        return {"order": order, "freed": freed}

    def evict(self, count: int) -> list[int]:
        chosen = [block for block in self.queue if self.key[block] is not None][:count]
        for block in chosen:
            self._drop(block)
        return chosen

    def cached_free(self) -> list[int]:
        return [block for block in self.queue if self.key[block] is not None]


def _expected_example() -> dict[str, object]:
    cache = _Cache(_DESIGN_BLOCKS, _DESIGN_SIZE, {})
    steps = []
    for time, operation, name, tokens, count, page in _DESIGN:
        item = {
            "time": time,
            "operation": operation,
            "request": name,
            "from_page": page,
            "prompt_tokens": 0,
            "decode_tokens": 0,
            "hit_blocks": [],
            "hit_tokens": 0,
            "new_blocks": [],
            "evicted": [],
            "cached": [],
            "released": [],
            "freed": [],
        }
        if operation == "admit":
            done = cache.admit(name, tokens, cache.chain(tokens))
            item.update(
                prompt_tokens=len(tokens),
                hit_blocks=done["hits"],
                hit_tokens=len(done["hits"]) * _DESIGN_SIZE,
                new_blocks=done["fresh"],
                evicted=done["evicted"],
                cached=done["cached"],
            )
        elif operation == "decode":
            done = [cache.decode(name, token) for token in tokens]
            item.update(
                decode_tokens=len(tokens),
                new_blocks=[one["block"] for one in done if one["allocated"]],
                evicted=[block for one in done for block in one["evicted"]],
                cached=[one["block"] for one in done if one["cached"]],
            )
        elif operation == "finish":
            done = cache.finish(name)
            item.update(released=done["order"], freed=done["freed"])
        else:
            item.update(evicted=cache.evict(count))
        item.update(
            block_table=list(cache.tables.get(name, [])),
            free_queue=list(cache.queue),
            cached_free=cache.cached_free(),
        )
        steps.append(item)
    return {
        "block_size": _DESIGN_SIZE,
        "blocks": _DESIGN_BLOCKS,
        "steps": steps,
        "prompt_tokens": cache.queries,
        "hit_tokens": cache.hits,
        "computed_prefill_tokens": cache.queries - cache.hits,
        "hit_rate": _ratio(Fraction(cache.hits, cache.queries)),
        "evictions": cache.evictions,
        "peak_used_blocks": cache.peak,
    }


def _run(
    workload: str,
    requests: list[tuple],
    size: int,
    capacity: int,
    limit: int,
    names: dict,
    cold: str,
) -> dict[str, object]:
    cache = _Cache(capacity // size, size, names)
    chains = {name: cache.chain(prompt) for name, prompt, _, _ in requests}

    def blocks(tokens: int) -> int:
        return -(-tokens // size)

    waiting = list(requests)
    running: dict[str, list] = {}
    finished: set[str] = set()
    steps = waits = 0
    while waiting or running:
        reserved = sum(
            blocks(len(item[1]) + len(item[2])) - len(cache.tables[name])
            for name, (item, _) in running.items()
        )
        for item in list(waiting):
            name, prompt, output, after = item
            if len(running) >= limit:
                break
            if after is not None and after not in finished:
                continue
            _, new, free_hits = cache.plan(chains[name], len(prompt))
            later = blocks(len(prompt) + len(output)) - blocks(len(prompt))
            if new + free_hits + later + reserved > len(cache.queue):
                waits += 1
                break
            cache.admit(name, prompt, chains[name])
            waiting.remove(item)
            running[name] = [item, 0]
            reserved += later
        _require(bool(running), f"{workload}: no request can start")
        for name in list(running):
            item, made = running[name]
            cache.decode(name, item[2][made])
            running[name][1] = made + 1
            if made + 1 == len(item[2]):
                cache.finish(name)
                del running[name]
                finished.add(name)
        steps += 1
    return {
        "workload": workload,
        "block_size": size,
        "cache_tokens": capacity,
        "cache_blocks": capacity // size,
        "max_running": limit,
        "requests": cache.requests,
        "steps": steps,
        "admission_waits": waits,
        "prompt_tokens": cache.queries,
        "hit_tokens": cache.hits,
        "computed_prefill_tokens": cache.queries - cache.hits,
        "decode_tokens": cache.decoded,
        "hit_rate": _ratio(Fraction(cache.hits, cache.queries)),
        "peak_used_blocks": cache.peak,
        "peak_used_tokens": cache.peak * size,
        "peak_logical_blocks": cache.peak_logical,
        "evictions": cache.evictions,
        "duplicates": cache.duplicates,
        "kv_content_sha256": cold,
        "kv_matches_cold_run": True,
    }


def _check_cache(raw: Mapping, actual: object) -> dict[str, object]:
    _require(
        isinstance(actual, dict) and set(actual) == {"workloads", "runs"},
        "cache fields do not match",
    )
    requests = _requests(raw)
    cold = {name: _cold(requests[name]) for name in _WORKLOADS}
    workloads = [
        {
            "name": name,
            "requests": len(requests[name]),
            "prompt_tokens": sum(len(item[1]) for item in requests[name]),
            "output_tokens": sum(len(item[2]) for item in requests[name]),
            "longest_request_tokens": max(
                len(item[1]) + len(item[2]) for item in requests[name]
            ),
            "cold_kv_sha256": cold[name],
        }
        for name in _WORKLOADS
    ]
    _compare(workloads, actual["workloads"], "cache.workloads")
    grid = [
        (name, size, tokens)
        for name in _WORKLOADS
        for size in raw["block_sizes"]
        for tokens in raw["cache_tokens"]
    ]
    rows = actual["runs"]
    _require(
        isinstance(rows, list) and len(rows) == len(grid),
        "cache.runs rows do not match",
    )
    names: dict[int, dict] = {size: {} for size in raw["block_sizes"]}
    runs = []
    for index, (name, size, tokens) in enumerate(grid):
        expected = _run(
            name,
            requests[name],
            size,
            tokens,
            raw["max_running"],
            names[size],
            cold[name],
        )
        # Compare each run as soon as it is known, so the first bad one is named.
        _compare(expected, rows[index], f"cache.runs[{index}]")
        runs.append(expected)
    return {"workloads": workloads, "runs": runs}


# The disaggregation model, from the raw embedded configs.


def _ms(value: Fraction) -> dict[str, object]:
    return _ratio(value * 1000)


def _bound(compute: Fraction, memory: Fraction) -> str:
    return "compute" if compute >= memory else "memory"


def _expected_disaggregation(raw: Mapping, references: Mapping) -> dict[str, object]:
    spec = raw["disaggregation"]
    plan = references["model_plan"]["content"]
    devices = references["devices"]["content"]
    links = references["links"]["content"]
    by_device = {item["key"]: item for item in devices["devices"]}
    by_system = {item["key"]: item for item in links["systems"]}
    nvlink_us = Fraction(links["latency"]["nvlink_step_microseconds"]["value"])
    network_us = Fraction(links["latency"]["network_step_microseconds"]["value"])
    n, layers, heads = plan["parameter_count"], plan["layers"], plan["query_heads"]
    kv_heads, size, width = (
        plan["kv_heads"],
        plan["head_dim"],
        plan["bytes_per_element"],
    )
    per_token = 2 * layers * kv_heads * size * width
    weights = n * width
    streams, path = spec["decode_streams"], spec["math_path"]
    pairs, cells = [], []
    for pair in spec["pairs"]:
        device, system = by_device[pair["device"]], by_system[pair["system"]]
        listed = device["paths"][path]["listed_tflops"]
        tflops = Fraction(listed["value"])
        if listed["with_sparsity"]:
            tflops /= devices["sparsity"]["factor"]
        peak = tflops * 10**12
        gbps = Fraction(device["memory_bandwidth_gb_per_second"]["value"])
        bandwidth = gbps * _GIGA
        nvlink = (
            system["nvlink_links_per_gpu"]["value"]
            * Fraction(system["nvlink_link_gb_per_second_each_direction"]["value"])
            * _GIGA
        )
        port = Fraction(system["port_gbit_per_second"]["value"]) * _GIGA / 8
        pairs.append(
            {
                "device": device["key"],
                "device_name": device["name"],
                "target": device["target"],
                "math_path": path,
                "peak_tflops": _ratio(tflops),
                "memory_gb_per_second": _ratio(gbps),
                "system": system["key"],
                "nvlink_gb_per_second": _ratio(nvlink / _GIGA),
                "infiniband_port_gb_per_second": _ratio(port / _GIGA),
                "nvlink_latency_microseconds": _ratio(nvlink_us),
                "network_latency_microseconds": _ratio(network_us),
            }
        )
        for prompt in spec["prompt_tokens"]:
            prefill = 2 * n * prompt + 4 * layers * heads * size * prompt * prompt
            for output in spec["output_tokens"]:
                context = prompt + output // 2
                decode = 2 * n * streams + 4 * layers * streams * heads * size * context
                memory = (
                    Fraction(weights + streams * context * per_token, 1) / bandwidth
                )
                arrivals = Fraction(streams, output)
                p_compute = Fraction(prefill) / peak
                p_memory = Fraction(weights) / bandwidth
                d_compute = Fraction(decode) / peak
                c_compute = (decode + arrivals * prefill) / peak
                t_p = max(p_compute, p_memory)
                t_d = max(d_compute, memory)
                t_c = max(c_compute, memory)
                removed = output * (t_c - t_d)
                moved = prompt * per_token
                rows = []
                for name, rate, micro in (
                    ("nvlink", nvlink, nvlink_us),
                    ("infiniband", port, network_us),
                ):
                    latency = micro / 10**6
                    move = latency + Fraction(moved) / rate
                    share = arrivals * move / t_d
                    less, keeps = move < removed, share <= 1
                    spare = removed - latency
                    rows.append(
                        {
                            "link": name,
                            "rate_gb_per_second": _ratio(rate / _GIGA),
                            "latency_microseconds": _ratio(micro),
                            "kv_move_ms": _ms(move),
                            "link_share": _ratio(share),
                            "moving_costs_less": less,
                            "link_keeps_up": keeps,
                            "break_even_gb_per_second": (
                                None if spare <= 0 else _ratio(moved / spare / _GIGA)
                            ),
                            "verdict": (
                                "colocate"
                                if not less
                                else "disaggregate"
                                if keeps
                                else "link-bound"
                            ),
                        }
                    )
                cells.append(
                    {
                        "device": device["key"],
                        "system": system["key"],
                        "prompt_tokens": prompt,
                        "output_tokens": output,
                        "decode_streams": streams,
                        "context_tokens": context,
                        "kv_bytes_per_token": per_token,
                        "prompt_kv_bytes": moved,
                        "prefill_ms": _ms(t_p),
                        "prefill_bound": _bound(p_compute, p_memory),
                        "decode_step_ms": _ms(t_d),
                        "decode_bound": _bound(d_compute, memory),
                        "colocated_step_ms": _ms(t_c),
                        "colocated_bound": _bound(c_compute, memory),
                        "interference_per_step_ms": _ms(t_c - t_d),
                        "interference_removed_ms": _ms(removed),
                        "tail_itl_unchunked_ms": _ms(t_d + t_p),
                        "prefill_gpus_per_decode_gpu": _ratio(arrivals * t_p / t_d),
                        "links": rows,
                    }
                )
    return {
        "model": True,
        "measured": False,
        "math_path": path,
        "decode_streams": streams,
        "inputs": {
            "model_plan": {
                "name": plan["name"],
                "parameter_count": n,
                "layers": layers,
                "query_heads": heads,
                "kv_heads": kv_heads,
                "head_dim": size,
                "bytes_per_element": width,
                "context_tokens": plan["context_tokens"],
                "weight_bytes": weights,
                "kv_bytes_per_token": per_token,
                "kv_budget_bytes": plan["total_device_bytes"]
                - plan["model_bytes"]
                - plan["runtime_reserve_bytes"],
            },
            "pairs": pairs,
        },
        "cells": cells,
    }


def _expected_summary(example: Mapping, cache: Mapping, model: Mapping) -> dict:
    runs, cells = cache["runs"], model["cells"]
    best = {}
    for name in _WORKLOADS:
        mine = [run for run in runs if run["workload"] == name]
        top = mine[0]
        for run in mine[1:]:
            # Most hit tokens; on a tie, the smaller block size, then the smaller cache.
            if (run["hit_tokens"], -run["block_size"], -run["cache_tokens"]) > (
                top["hit_tokens"],
                -top["block_size"],
                -top["cache_tokens"],
            ):
                top = run
        best[name] = {
            "block_size": top["block_size"],
            "cache_tokens": top["cache_tokens"],
            "hit_rate": top["hit_rate"],
        }
    counts = {link: dict.fromkeys(_VERDICTS, 0) for link in _LINKS}
    for cell in cells:
        for row in cell["links"]:
            counts[row["link"]][row["verdict"]] += 1
    return {
        "example_steps": len(example["steps"]),
        "example_steps_from_page": sum(1 for s in example["steps"] if s["from_page"]),
        "runs": len(runs),
        "runs_matching_cold_kv": sum(1 for run in runs if run["kv_matches_cold_run"]),
        "saved_prefill_tokens": sum(run["hit_tokens"] for run in runs),
        "best_hit_rate": best,
        "cells": len(cells),
        "prefill_compute_bound_cells": sum(
            1 for cell in cells if cell["prefill_bound"] == "compute"
        ),
        "decode_memory_bound_cells": sum(
            1 for cell in cells if cell["decode_bound"] == "memory"
        ),
        "verdicts": counts,
    }


def _check_references(references: object, raw: Mapping) -> None:
    _require(
        isinstance(references, dict) and set(references) == set(_ROLES),
        "references fields do not match",
    )
    pinned = raw["disaggregation"]["references"]
    for role in _ROLES:
        item = references[role]
        _require(
            isinstance(item, dict) and set(item) == {"file", "sha256", "content"},
            f"references.{role} fields do not match",
        )
        _require(
            item["file"] == pinned[role]["file"]
            and item["sha256"] == pinned[role]["sha256"],
            f"references.{role} is not the file and digest that the config pins",
        )
        _require(
            _digest(item["content"]) == item["sha256"],
            f"references.{role} content does not match its pinned digest",
        )


def _verify(
    report: Mapping[str, object],
    config: PrefixCacheConfig | None,
    references: Mapping | None,
) -> PrefixCacheConfig:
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
    except (PrefixCacheError, TypeError) as error:
        raise PrefixCacheVerificationError(
            f"embedded config is invalid: {error}"
        ) from error
    _compare(embedded.to_mapping(), report["config"], "config")
    if config is not None:
        if type(config) is not PrefixCacheConfig:
            raise TypeError("config must be PrefixCacheConfig")
        _require(config == embedded, "report was not built from this config")
    _require(
        report["config_sha256"] == _digest(report["config"]),
        "config_sha256 does not match the config",
    )
    raw = report["config"]
    _check_references(report["references"], raw)
    if references is not None:
        _compare(
            {role: dict(item) for role, item in references.items()},
            report["references"],
            "references",
        )
    _compare(rule_mapping(), report["rules"], "rules")
    try:
        model = _expected_disaggregation(raw, report["references"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise PrefixCacheVerificationError(
            f"the embedded references cannot feed the model: {error!r}"
        ) from error
    _compare(model, report["disaggregation"], "disaggregation")
    example = _expected_example()
    _compare(example, report["lifecycle_example"], "lifecycle_example")
    cache = _check_cache(raw["cache"], report["cache"])
    _compare(_expected_summary(example, cache, model), report["summary"], "summary")
    try:
        rebuilt = seal_report(build_report(embedded, report["references"]))
    except PrefixCacheError as error:
        # The model above has none of the lab's loader, budget or pair checks,
        # so a crafted report can match every section and still fail here.
        # The report was read, so this is a rejection, not an invalid input.
        raise PrefixCacheVerificationError(
            f"the embedded config and references do not rebuild the report: {error}"
        ) from error
    _require(
        canonical_json_bytes(rebuilt) == canonical_json_bytes(dict(report)),
        "report differs from a fresh build of its config",
    )
    return embedded


def verify_report(
    report: object,
    *,
    config: PrefixCacheConfig | None = None,
    references: Mapping | None = None,
) -> PrefixCacheConfig:
    """Return the report's config only if every field reproduces.

    With ``config`` and ``references`` from the files, the report must also
    come from that config and embed those exact referenced configs.
    """

    if not isinstance(report, Mapping) or set(report) != _REPORT_FIELDS:
        raise PrefixCacheVerificationError("report fields do not match the schema")
    try:
        return _verify(report, config, references)
    except KernelLaunchVerificationError as error:
        raise PrefixCacheVerificationError(str(error)) from error


def load_report(
    path: Path,
    *,
    config: PrefixCacheConfig | None = None,
    references: Mapping | None = None,
) -> dict[str, object]:
    """Load canonical report bytes and verify every field.

    A file that cannot be read raises ``PrefixCacheError``. A file that was
    read but is not a canonical, reproducible report raises
    ``PrefixCacheVerificationError``.
    """

    try:
        payload = read_bounded(path, limit=MAX_REPORT_BYTES, label="report")
    except KernelLaunchError as error:
        raise PrefixCacheError(str(error)) from error
    try:
        report = loads_strict(payload, label="report")
    except KernelLaunchError as error:
        raise PrefixCacheVerificationError(str(error)) from error
    _require(type(report) is dict, "report must be a JSON object")
    _require(
        payload == canonical_json_bytes(report) + b"\n",
        "report bytes are not canonical JSON",
    )
    verify_report(report, config=config, references=references)
    return report
