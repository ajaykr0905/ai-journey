"""Independent verification of sealed Day 89 reports, on the CPU.

The verifier trusts no number in a report. It checks the field set, the
fixed evidence boundary and the SHA-256 seal, parses the embedded config and
checks the embedded Day 87 config against the digest that the config pins.
It can bind the report to a config file and the Day 87 file beside it. Then
it recomputes every section with its own code instead of the lab's:

* the Day 87 requests and their cold KV digests with the independent code
  of the Day 87 verifier;
* the radix cache as a trie with one node per token. A flag marks the last
  token of each radix edge, so a split only sets a flag, and an eviction
  removes the tokens from a leaf up to the flag above it. The model shares
  no code with ``radix_cache_tree``. It finds a match from the path that it
  found last time for the same request. An eviction removes a leaf, so a
  node lives only while its ancestors live, and the deepest live node of
  that path is a binary search away;
* the block cache with the list cache of the Day 87 verifier, and the
  cached tokens of that cache with a count of its own;
* the run loop, both orders, the worked example, the five cases, the
  Theorem 3.1 batch, the starvation case and every simulated time, in
  fractions.

JSON types are compared strictly: an integer never matches a bool or a
float. The first field that differs is named. Last, the report must equal,
byte for byte, a fresh build of the lab code from its config and reference.
"""

from __future__ import annotations

import heapq
import json
from collections.abc import Mapping
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_json_bytes, loads_strict, read_bounded
from .kernel_launch_verify import KernelLaunchVerificationError, _compare
from .prefix_cache_blocks import PrefixCacheError
from .prefix_cache_config import parse_config as parse_day87_config
from .prefix_cache_verify import _Cache, _cold, _requests
from .radix_cache_config import RadixCacheConfig, parse_config
from .radix_cache_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    REPORT_KIND,
    SCHEMA_VERSION,
    build_report,
    rule_mapping,
    seal_report,
)
from .radix_cache_tree import RadixCacheError

MAX_REPORT_BYTES = 4 * 1024 * 1024
# Pinned here independently of the modules that the build uses.
_PLACES = 6
_WORKLOADS = ("shared-system-prompt", "multi-turn-chat", "few-shot")
_RULES = ("finish", "prefill")
_ORDERS = ("fcfs", "lspf")
_COSTS = ("prefill_microseconds_per_token", "decode_microseconds_per_token")
_SYSTEM = tuple(range(1, 7))
_EXAMPLE_CAPACITY = 22
_EXAMPLE = (
    (1, "admit", "r1", _SYSTEM + (11, 12), 0),
    (2, "decode", "r1", (13, 14), 0),
    (3, "finish", "r1", (), 0),
    (4, "admit", "r2", _SYSTEM + (11, 12, 13, 14, 21, 22), 0),
    (5, "decode", "r2", (23, 24), 0),
    (6, "finish", "r2", (), 0),
    (7, "admit", "r3", _SYSTEM + (31, 32), 0),
    (8, "admit", "r4", tuple(range(41, 49)), 0),
    (9, "decode", "r4", (49, 50), 0),
    (10, "decode", "r3", (33, 34), 0),
    (11, "finish", "r3", (), 0),
    (12, "finish", "r4", (), 0),
    (13, "admit", "r5", _SYSTEM + (31, 32, 33, 34), 0),
    (14, "decode", "r5", (35,), 0),
    (15, "finish", "r5", (), 0),
    (16, "evict", None, (), 5),
)
_CASE_SIZE = 4
_TWENTY = tuple(range(1, 21))
_CASES = (
    (
        "prefix-ends-inside-a-block",
        64,
        1,
        (
            ("r1", tuple(range(1, 11)), (90,), None),
            ("r2", (1, 2, 3, 4, 5, 6, 21, 22, 23, 24), (91,), "r1"),
        ),
    ),
    (
        "fully-cached-prompt",
        64,
        1,
        (
            ("r1", tuple(range(1, 17)), (90,), None),
            ("r2", tuple(range(1, 17)), (91,), "r1"),
        ),
    ),
    (
        "partial-last-block",
        64,
        1,
        (
            ("r1", tuple(range(1, 7)), (7, 8, 9), None),
            ("r2", tuple(range(1, 10)) + (30,), (91,), "r1"),
        ),
    ),
    (
        "same-step-sharing",
        64,
        2,
        (
            ("r1", tuple(range(1, 9)) + (11, 12), (90,), None),
            ("r2", tuple(range(1, 9)) + (21, 22), (91,), None),
        ),
    ),
    (
        "whole-leaf-eviction",
        28,
        1,
        (
            ("r1", _TWENTY, (21, 22, 23, 24), None),
            ("r2", (50, 51, 52, 53, 54), (55,), "r1"),
            ("r3", _TWENTY, (90,), "r2"),
        ),
    ),
)
_REPORT_FIELDS = {
    "schema_version",
    "kind",
    "config",
    "config_sha256",
    "references",
    "rules",
    "tree_example",
    "cases",
    "case_sides",
    "compare",
    "schedule",
    "summary",
    "evidence_boundary",
    DIGEST_FIELD,
}


class RadixCacheVerificationError(RadixCacheError):
    """Raised when a report does not reproduce from its declared config."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RadixCacheVerificationError(message)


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


def _runs_text(tokens: list[int]) -> str:
    parts, index = [], 0
    while index < len(tokens):
        end = index
        while end + 1 < len(tokens) and tokens[end + 1] == tokens[end] + 1:
            end += 1
        first, last = tokens[index], tokens[end]
        parts.append(str(first) if first == last else f"{first}-{last}")
        index = end + 1
    return ",".join(parts)


# The radix cache as a trie of tokens with a flag on the last token of each edge.


class _Radix:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.down: list[dict[int, int]] = [{}]
        self.up = [-1]
        self.token = [-1]
        self.ref = [0]
        self.stamp = [0]
        self.end = [True]
        self.alive = [True]
        self.ends: set[int] = set()
        self.memo: dict[str, list[int]] = {}
        self.clock = 0
        self.tree = self.protected = self.private = 0
        self.splits = self.evicted_nodes = self.evicted_tokens = self.duplicates = 0
        self.peak_used = self.peak_cached = 0

    def free(self) -> int:
        return self.capacity - self.tree - self.private

    def evictable(self) -> int:
        return self.tree - self.protected

    def _peaks(self) -> None:
        self.peak_used = max(self.peak_used, self.protected + self.private)
        self.peak_cached = max(self.peak_cached, self.tree + self.private)

    def _path(self, key: str, tokens: tuple[int, ...]) -> list[int]:
        ids = self.memo.get(key, [])
        low, high = 0, len(ids)
        while low < high:
            middle = (low + high) // 2
            if self.alive[ids[middle]]:
                low = middle + 1
            else:
                high = middle
        del ids[low:]
        node = ids[-1] if ids else 0
        while len(ids) < len(tokens):
            nxt = self.down[node].get(tokens[len(ids)])
            if nxt is None:
                break
            ids.append(nxt)
            node = nxt
        self.memo[key] = ids
        return ids

    def peek(self, key: str, tokens: tuple[int, ...]) -> tuple[int, int]:
        ids = self._path(key, tokens)
        # Counts never grow toward a leaf, so the free part is a suffix.
        low, high = 0, len(ids)
        while low < high:
            middle = (low + high) // 2
            if self.ref[ids[middle]] > 0:
                low = middle + 1
            else:
                high = middle
        return len(ids), len(ids) - low

    def _edge(self, node: int) -> tuple[list[int], list[int]]:
        """Return the head of the edge up to ``node`` and the tail after it."""

        head, walk = [], node
        while walk != 0:
            head.append(self.token[walk])
            if walk != node and self.end[walk]:
                head.pop()
                break
            walk = self.up[walk]
        tail, walk = [], node
        while not self.end[walk]:
            (walk,) = self.down[walk].values()
            tail.append(self.token[walk])
        return head[::-1], tail

    def _mark(self, node: int, splits: list) -> None:
        if node != 0 and not self.end[node]:
            head, tail = self._edge(node)
            splits.append([_runs_text(head), _runs_text(tail)])
            self.end[node] = True
            self.ends.add(node)
            self.splits += 1

    def match(self, key: str, tokens: tuple[int, ...]) -> tuple[int, int, list]:
        ids = self._path(key, tokens)
        self.clock += 1
        for node in ids:
            self.stamp[node] = self.clock
        splits: list = []
        if ids:
            self._mark(ids[-1], splits)
        return (ids[-1] if ids else 0), len(ids), splits

    def insert(self, tokens: tuple[int, ...], held: int) -> tuple[int, int, int, list]:
        ids, node = [], 0
        while len(ids) < len(tokens):
            nxt = self.down[node].get(tokens[len(ids)])
            if nxt is None:
                break
            ids.append(nxt)
            node = nxt
        new = len(tokens) - len(ids)
        _require(new <= held <= self.private, "an insert adds tokens nobody held")
        self.clock += 1
        for item in ids:
            self.stamp[item] = self.clock
        splits: list = []
        if ids:
            self._mark(ids[-1], splits)
        for token in tokens[len(ids) :]:
            child = len(self.up)
            self.down.append({})
            self.up.append(node)
            self.token.append(token)
            self.ref.append(0)
            self.stamp.append(self.clock)
            self.end.append(False)
            self.alive.append(True)
            self.down[node][token] = child
            node = child
        if new:
            self.end[node] = True
            self.ends.add(node)
        self.tree += new
        self.private -= held
        self.duplicates += held - new
        self._peaks()
        return node, new, held - new, splits

    def lock(self, node: int) -> None:
        while node != 0:
            if self.ref[node] == 0:
                self.protected += 1
            self.ref[node] += 1
            node = self.up[node]
        self._peaks()

    def unlock(self, node: int) -> None:
        while node != 0:
            _require(self.ref[node] > 0, "an unlock finds a free token")
            self.ref[node] -= 1
            if self.ref[node] == 0:
                self.protected -= 1
            node = self.up[node]

    def reserve(self, count: int) -> list[str]:
        evicted: list[str] = []
        if self.free() < count:
            _require(
                count <= self.free() + self.evictable(),
                "a reservation exceeds the free and evictable tokens",
            )
            evicted = self.evict(count - self.free())
        self.private += count
        self._peaks()
        return evicted

    def evict(self, count: int) -> list[str]:
        heap = [
            (self.stamp[node], node)
            for node in self.ends
            if not self.down[node] and self.ref[node] == 0
        ]
        _require(
            len({stamp for stamp, _ in heap}) == len(heap),
            "two evictable leaves share a stamp",
        )
        heapq.heapify(heap)
        freed, evicted = 0, []
        while freed < count and heap:
            _, node = heapq.heappop(heap)
            gone = []
            while True:
                gone.append(self.token[node])
                parent = self.up[node]
                self.alive[node] = False
                self.ends.discard(node)
                del self.down[parent][self.token[node]]
                node = parent
                if self.end[node]:
                    break
            self.tree -= len(gone)
            freed += len(gone)
            self.evicted_nodes += 1
            self.evicted_tokens += len(gone)
            evicted.append(_runs_text(gone[::-1]))
            if node != 0 and not self.down[node] and self.ref[node] == 0:
                heapq.heappush(heap, (self.stamp[node], node))
        return evicted

    def render(self) -> str:
        def chains(start: int) -> list[str]:
            found = []
            for token in sorted(self.down[start]):
                node, edge = self.down[start][token], []
                while True:
                    edge.append(self.token[node])
                    if self.end[node]:
                        break
                    (node,) = self.down[node].values()
                mark = f"@{self.ref[node]}" if self.ref[node] else ""
                inner = " ".join(chains(node))
                found.append(
                    _runs_text(edge) + mark + (f"{{{inner}}}" if inner else "")
                )
            return found

        return " ".join(chains(0)) or "-"


class _RadixSide:
    def __init__(self, capacity: int, rule: str) -> None:
        self.cache = _Radix(capacity)
        self.rule = rule
        self.capacity = capacity
        self.label = f"radix-{rule}"
        self.live: dict[str, dict] = {}
        self.hits: dict[str, int] = {}
        self.requests = self.queries = self.hit_tokens = self.decoded = 0

    def hit(self, item: tuple) -> int:
        return self.cache.peek(item[0], item[1][:-1])[0]

    def later(self, item: tuple) -> int:
        return len(item[2])

    def fits(self, item: tuple, reserved: int) -> bool:
        hit, unprotected = self.cache.peek(item[0], item[1][:-1])
        need = len(item[1]) - hit + len(item[2])
        cache = self.cache
        return need + reserved <= cache.free() + cache.evictable() - unprotected

    def remaining(self, name: str) -> int:
        return self.live[name]["left"]

    def admit(self, item: tuple) -> dict:
        name, prompt = item[0], item[1]
        cache = self.cache
        node, hit, splits = cache.match(name, prompt[:-1])
        cache.lock(node)
        computed = len(prompt) - hit
        evicted = cache.reserve(computed)
        held, inserted, duplicate = computed, 0, 0
        if self.rule == "prefill":
            end, inserted, duplicate, more = cache.insert(prompt, computed)
            cache.lock(end)
            cache.unlock(node)
            node, held, splits = end, 0, splits + more
        self.live[name] = {
            "tokens": list(prompt),
            "node": node,
            "held": held,
            "left": len(item[2]),
        }
        self.hits[name] = hit
        self.requests += 1
        self.queries += len(prompt)
        self.hit_tokens += hit
        return {
            "prompt_tokens": len(prompt),
            "hit_tokens": hit,
            "computed_tokens": computed,
            "splits": splits,
            "evicted": evicted,
            "inserted_tokens": inserted,
            "duplicate_tokens": duplicate,
        }

    def decode(self, name: str, token: int) -> list[str]:
        request = self.live[name]
        evicted = self.cache.reserve(1)
        request["tokens"].append(token)
        request["held"] += 1
        request["left"] -= 1
        self.decoded += 1
        return evicted

    def finish(self, name: str) -> dict:
        request = self.live.pop(name)
        _, inserted, duplicate, splits = self.cache.insert(
            tuple(request["tokens"]), request["held"]
        )
        self.cache.unlock(request["node"])
        return {
            "splits": splits,
            "inserted_tokens": inserted,
            "duplicate_tokens": duplicate,
        }

    def counts(self) -> dict[str, int]:
        cache = self.cache
        return {
            "prompt_tokens": self.queries,
            "hit_tokens": self.hit_tokens,
            "computed_prefill_tokens": self.queries - self.hit_tokens,
            "decode_tokens": self.decoded,
            "peak_used_slots": cache.peak_used,
            "peak_cached_tokens": cache.peak_cached,
            "evictions": cache.evicted_nodes,
            "evicted_tokens": cache.evicted_tokens,
            "duplicates": cache.duplicates,
            "splits": cache.splits,
        }


class _BlockSide:
    def __init__(self, capacity: int, size: int) -> None:
        self.cache = _Cache(capacity // size, size, {})
        self.size = size
        self.capacity = capacity
        self.label = f"block-{size}"
        self.chains: dict[str, list[int]] = {}
        self.life: dict[str, int] = {}
        self.hits: dict[str, int] = {}
        self.resident = self.peak = 0

    def _chain(self, item: tuple) -> list[int]:
        if item[0] not in self.chains:
            self.chains[item[0]] = self.cache.chain(item[1])
        return self.chains[item[0]]

    def _blocks(self, tokens: int) -> int:
        return -(-tokens // self.size)

    def hit(self, item: tuple) -> int:
        return len(self.cache.plan(self._chain(item), len(item[1]))[0]) * self.size

    def later(self, item: tuple) -> int:
        total = len(item[1]) + len(item[2])
        return self._blocks(total) - self._blocks(len(item[1]))

    def fits(self, item: tuple, reserved: int) -> bool:
        _, new, free_hits = self.cache.plan(self._chain(item), len(item[1]))
        need = new + free_hits + self.later(item)
        return need + reserved <= len(self.cache.queue)

    def remaining(self, name: str) -> int:
        return self.life[name] - len(self.cache.tables[name])

    def admit(self, item: tuple) -> None:
        done = self.cache.admit(item[0], item[1], self._chain(item))
        self.life[item[0]] = self._blocks(len(item[1]) + len(item[2]))
        self.hits[item[0]] = len(done["hits"]) * self.size
        computed = len(item[1]) - len(done["hits"]) * self.size
        self.resident += computed - len(done["evicted"]) * self.size
        self.peak = max(self.peak, self.resident)

    def decode(self, name: str, token: int) -> None:
        done = self.cache.decode(name, token)
        self.resident += 1 - len(done["evicted"]) * self.size
        self.peak = max(self.peak, self.resident)

    def finish(self, name: str) -> None:
        held = len(self.cache.tokens[name])
        table = list(self.cache.tables[name])
        done = self.cache.finish(name)
        for block in done["freed"]:
            if self.cache.key[block] is None:
                # Only a partial last block has no key, and nobody shares it.
                _require(block == table[-1], "a full block lost its key")
                self.resident -= held - (len(table) - 1) * self.size
        del self.life[name]

    def counts(self) -> dict[str, int]:
        cache = self.cache
        return {
            "prompt_tokens": cache.queries,
            "hit_tokens": cache.hits,
            "computed_prefill_tokens": cache.queries - cache.hits,
            "decode_tokens": cache.decoded,
            "peak_used_slots": cache.peak * self.size,
            "peak_cached_tokens": self.peak,
            "evictions": cache.evictions,
            "evicted_tokens": cache.evictions * self.size,
            "duplicates": cache.duplicates,
            "splits": 0,
        }


def _side(label: str, capacity: int):
    kind, _, value = label.partition("-")
    if kind == "block":
        return _BlockSide(capacity, int(value))
    return _RadixSide(capacity, value)


def _serve(requests: list[tuple], side, order: str, limit: int) -> dict[str, object]:
    by_name = {item[0]: item for item in requests}
    waiting = list(requests)
    running: dict[str, int] = {}
    finished: dict[str, int] = {}
    waits: dict[str, int] = {}
    steps = stalls = 0
    while waiting or running:
        ready = [item for item in waiting if item[3] is None or item[3] in finished]
        if ready and len(running) < limit:
            reserved = sum(side.remaining(name) for name in running)
            if order == "lspf":
                hit = {item[0]: side.hit(item) for item in ready}
                ready.sort(key=lambda item: -hit[item[0]])
            for item in ready:
                if len(running) >= limit:
                    break
                if not side.fits(item, reserved):
                    stalls += 1
                    break
                side.admit(item)
                waiting.remove(item)
                running[item[0]] = 0
                reserved += side.later(item)
                start = 0 if item[3] is None else finished[item[3]] + 1
                waits[item[0]] = steps - start
        _require(bool(running), "a recomputed run is stuck")
        for name in list(running):
            output = by_name[name][2]
            side.decode(name, output[running[name]])
            running[name] += 1
            if running[name] == len(output):
                side.finish(name)
                del running[name]
                finished[name] = steps
        steps += 1
    return {"steps": steps, "stalls": stalls, "waits": waits}


def _run(
    workload: str,
    requests: list[tuple],
    label: str,
    capacity: int,
    order: str,
    limit: int,
    cold: str,
) -> tuple[dict[str, object], dict, object]:
    side = _side(label, capacity)
    served = _serve(requests, side, order, limit)
    counts = side.counts()
    waits = served["waits"]
    row = {
        "workload": workload,
        "cache": label,
        "order": order,
        "cache_tokens": capacity,
        "max_running": limit,
        "requests": len(requests),
        "steps": served["steps"],
        "admission_waits": served["stalls"],
        **counts,
        "hit_rate": _ratio(Fraction(counts["hit_tokens"], counts["prompt_tokens"])),
        "max_wait_steps": max(waits.values()),
        "total_wait_steps": sum(waits.values()),
        "kv_content_sha256": cold,
        "kv_matches_cold_run": True,
    }
    return row, waits, side


# The sections, recomputed.


def _expected_example() -> dict[str, object]:
    side = _RadixSide(_EXAMPLE_CAPACITY, "finish")
    cache = side.cache
    steps = []
    for time, operation, name, tokens, count in _EXAMPLE:
        item = {
            "time": time,
            "operation": operation,
            "request": name,
            "prompt_tokens": 0,
            "decode_tokens": 0,
            "hit_tokens": 0,
            "computed_tokens": 0,
            "splits": [],
            "evicted": [],
            "inserted_tokens": 0,
            "duplicate_tokens": 0,
        }
        if operation == "admit":
            item.update(side.admit((name, tokens, (), None)))
        elif operation == "decode":
            evicted = []
            for token in tokens:
                evicted += side.decode(name, token)
            item.update(decode_tokens=len(tokens), evicted=evicted)
        elif operation == "finish":
            item.update(side.finish(name))
        else:
            item.update(evicted=cache.evict(count))
        item.update(
            tree=cache.render(),
            free_tokens=cache.free(),
            evictable_tokens=cache.evictable(),
            protected_tokens=cache.protected,
            private_tokens=cache.private,
        )
        steps.append(item)
    return {
        "cache_tokens": _EXAMPLE_CAPACITY,
        "insert_rule": "finish",
        "steps": steps,
        "prompt_tokens": side.queries,
        "hit_tokens": side.hit_tokens,
        "computed_prefill_tokens": side.queries - side.hit_tokens,
        "hit_rate": _ratio(Fraction(side.hit_tokens, side.queries)),
        "splits": cache.splits,
        "evicted_nodes": cache.evicted_nodes,
        "evicted_tokens": cache.evicted_tokens,
        "duplicate_tokens": cache.duplicates,
        "peak_used_tokens": cache.peak_used,
        "peak_cached_tokens": cache.peak_cached,
    }


def _expected_cases() -> list[dict[str, object]]:
    found = []
    for name, capacity, limit, requests in _CASES:
        cold = _cold(list(requests))
        sides = []
        for label in (f"block-{_CASE_SIZE}", "radix-finish", "radix-prefill"):
            row, _, side = _run(
                name, list(requests), label, capacity, "fcfs", limit, cold
            )
            sides.append(
                {
                    "cache": label,
                    "hit_tokens": [side.hits[item[0]] for item in requests],
                    "evicted_tokens": row["evicted_tokens"],
                    "peak_cached_tokens": row["peak_cached_tokens"],
                    "kv_matches_cold_run": True,
                }
            )
        found.append(
            {
                "name": name,
                "block_size": _CASE_SIZE,
                "cache_tokens": capacity,
                "max_running": limit,
                "requests": [
                    {
                        "request": item[0],
                        "prompt": list(item[1]),
                        "output": list(item[2]),
                        "after": item[3],
                    }
                    for item in requests
                ],
                "sides": sides,
            }
        )
    return found


def _check_compare(cache: Mapping, actual: object, requests: dict, cold: dict) -> dict:
    _require(
        isinstance(actual, dict) and set(actual) == {"sides", "workloads", "runs"},
        "compare fields do not match",
    )
    sides = [f"block-{size}" for size in cache["block_sizes"]] + [
        f"radix-{rule}" for rule in _RULES
    ]
    _compare(sides, actual["sides"], "compare.sides")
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
    _compare(workloads, actual["workloads"], "compare.workloads")
    grid = [
        (name, tokens, label)
        for name in _WORKLOADS
        for tokens in cache["cache_tokens"]
        for label in sides
    ]
    rows = actual["runs"]
    _require(isinstance(rows, list) and len(rows) == len(grid), "compare.runs rows")
    runs = []
    for index, (name, tokens, label) in enumerate(grid):
        row, _, _ = _run(
            name,
            requests[name],
            label,
            tokens,
            "fcfs",
            cache["max_running"],
            cold[name],
        )
        _compare(row, rows[index], f"compare.runs[{index}]")
        runs.append(row)
    return {"sides": sides, "workloads": workloads, "runs": runs}


def _theorem() -> dict[str, object]:
    found = []
    for g in range(3):
        for s in range(3):
            for leaf in range(2):
                index = (g * 3 + s) * 2 + leaf
                prompt = (
                    tuple(10000 + 100 * g + i for i in range(16))
                    + tuple(20000 + 100 * (g * 3 + s) + i for i in range(8))
                    + tuple(30000 + 100 * index + i for i in range(4))
                )
                output = (40000 + 10 * index, 40000 + 10 * index + 1)
                found.append((f"tree-{g}{s}{leaf}", prompt, output, None))
    found.sort(key=lambda item: sha256(item[0].encode()).digest())
    capacity = 30
    prefixes = {item[1][:end] for item in found for end in range(1, 29)}
    prompt_tokens = 28 * len(found)
    rows = []
    for order in _ORDERS:
        row, _, _ = _run(
            "theorem-3-1-batch", found, "radix-finish", capacity, order, 1, ""
        )
        rows.append(
            {
                "order": order,
                "computed_prefill_tokens": row["computed_prefill_tokens"],
                "hit_tokens": row["hit_tokens"],
                "hit_rate": row["hit_rate"],
                "reaches_bound": row["computed_prefill_tokens"] == len(prefixes),
            }
        )
    return {
        "fanout": [3, 3, 2],
        "segment_tokens": [16, 8, 4],
        "output_tokens": 2,
        "insert_rule": "finish",
        "requests": len(found),
        "arrival_order": [item[0] for item in found],
        "cache_tokens": capacity,
        "max_running": 1,
        "prompt_tokens": prompt_tokens,
        "edge_tokens_bound": len(prefixes),
        "optimal_hit_rate": _ratio(
            Fraction(prompt_tokens - len(prefixes), prompt_tokens)
        ),
        "orders": rows,
    }


def _starvation() -> list[dict[str, object]]:
    rows = []
    prefix = tuple(range(1000, 1064))
    for hot in (2, 4, 8, 16):
        hots = [
            (
                f"hot-{k:02d}",
                prefix + tuple(2000 + 10 * k + i for i in range(8)),
                tuple(4000 + 10 * k + i for i in range(4)),
                None,
            )
            for k in range(hot)
        ]
        cold = ("cold", tuple(range(3000, 3072)), tuple(range(5000, 5004)), None)
        requests = [hots[0], cold, *hots[1:]]
        for order in _ORDERS:
            row, waits, _ = _run(
                "starvation", requests, "radix-finish", 80, order, 1, ""
            )
            rows.append(
                {
                    "hot_requests": hot,
                    "order": order,
                    "steps": row["steps"],
                    "cold_wait_steps": waits["cold"],
                    "max_wait_steps": row["max_wait_steps"],
                    "hit_tokens": row["hit_tokens"],
                    "computed_prefill_tokens": row["computed_prefill_tokens"],
                    "hit_rate": row["hit_rate"],
                }
            )
    return rows


def _check_schedule(
    raw: Mapping, cache: Mapping, actual: object, requests: dict, cold: dict
) -> dict:
    _require(
        isinstance(actual, dict)
        and set(actual)
        == {"sides", "orders", "costs_microseconds", "runs", "theorem", "starvation"},
        "schedule fields do not match",
    )
    sides = [f"radix-{rule}" for rule in _RULES]
    _compare(sides, actual["sides"], "schedule.sides")
    _compare(list(_ORDERS), actual["orders"], "schedule.orders")
    costs = [Fraction(raw["costs"][name]["value"]) for name in _COSTS]
    _compare(
        {name: _ratio(value) for name, value in zip(_COSTS, costs)},
        actual["costs_microseconds"],
        "schedule.costs_microseconds",
    )
    grid = [
        (name, tokens, label, order)
        for name in _WORKLOADS
        for tokens in cache["cache_tokens"]
        for label in sides
        for order in _ORDERS
    ]
    rows = actual["runs"]
    _require(isinstance(rows, list) and len(rows) == len(grid), "schedule.runs rows")
    runs = []
    for index, (name, tokens, label, order) in enumerate(grid):
        row, _, _ = _run(
            name, requests[name], label, tokens, order, cache["max_running"], cold[name]
        )
        seconds = (
            costs[0] * row["computed_prefill_tokens"] + costs[1] * row["decode_tokens"]
        ) / 10**6
        row.update(
            simulated_seconds=_ratio(seconds),
            output_tokens_per_simulated_second=_ratio(row["decode_tokens"] / seconds),
        )
        _compare(row, rows[index], f"schedule.runs[{index}]")
        runs.append(row)
    theorem = _theorem()
    _compare(theorem, actual["theorem"], "schedule.theorem")
    starvation = _starvation()
    _compare(starvation, actual["starvation"], "schedule.starvation")
    return {
        "sides": sides,
        "orders": list(_ORDERS),
        "runs": runs,
        "theorem": theorem,
        "starvation": starvation,
    }


def _expected_summary(
    example: Mapping, cases: list, compare: Mapping, schedule: Mapping
) -> dict:
    runs = compare["runs"]
    pairs: dict[tuple, dict] = {}
    for run in schedule["runs"]:
        key = (run["workload"], run["cache"], run["cache_tokens"])
        pairs.setdefault(key, {})[run["order"]] = run
    changes = {}
    for side in schedule["sides"]:
        more = same = fewer = longer = faster = 0
        for (_, cache, _), pair in pairs.items():
            if cache != side:
                continue
            first, second = pair["fcfs"], pair["lspf"]
            more += second["hit_tokens"] > first["hit_tokens"]
            same += second["hit_tokens"] == first["hit_tokens"]
            fewer += second["hit_tokens"] < first["hit_tokens"]
            longer += second["max_wait_steps"] > first["max_wait_steps"]
            a = second["output_tokens_per_simulated_second"]
            b = first["output_tokens_per_simulated_second"]
            faster += Fraction(a["numerator"], a["denominator"]) > Fraction(
                b["numerator"], b["denominator"]
            )
        changes[side] = {
            "more_hits": more,
            "same_hits": same,
            "fewer_hits": fewer,
            "longer_max_wait": longer,
            "higher_throughput": faster,
        }
    return {
        "example_steps": len(example["steps"]),
        "example_hit_rate": example["hit_rate"],
        "cases": len(cases),
        "case_hit_tokens": {
            case["name"]: {s["cache"]: sum(s["hit_tokens"]) for s in case["sides"]}
            for case in cases
        },
        "compare_runs": len(runs),
        "compare_runs_matching_cold_kv": len(runs),
        "saved_prefill_tokens": {
            side: sum(run["hit_tokens"] for run in runs if run["cache"] == side)
            for side in compare["sides"]
        },
        "schedule_runs": len(schedule["runs"]),
        "schedule_runs_matching_cold_kv": len(schedule["runs"]),
        "lspf_against_fcfs": changes,
        "theorem_reaches_bound": {
            row["order"]: row["reaches_bound"] for row in schedule["theorem"]["orders"]
        },
        "cold_wait_steps": {
            order: [
                row["cold_wait_steps"]
                for row in schedule["starvation"]
                if row["order"] == order
            ]
            for order in _ORDERS
        },
    }


def _check_reference(references: object, raw: Mapping) -> None:
    _require(
        isinstance(references, dict) and set(references) == {"workloads"},
        "references fields do not match",
    )
    item = references["workloads"]
    pinned = raw["workloads"]
    _require(
        isinstance(item, dict) and set(item) == {"file", "sha256", "content"},
        "references.workloads fields do not match",
    )
    _require(
        item["file"] == pinned["file"] and item["sha256"] == pinned["sha256"],
        "references.workloads is not the file and digest that the config pins",
    )
    _require(
        _digest(item["content"]) == item["sha256"],
        "references.workloads content does not match its pinned digest",
    )


def _verify(
    report: Mapping[str, object],
    config: RadixCacheConfig | None,
    reference: Mapping | None,
) -> RadixCacheConfig:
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
    except (RadixCacheError, ValueError, TypeError) as error:
        raise RadixCacheVerificationError(
            f"embedded config is invalid: {error}"
        ) from error
    _compare(embedded.to_mapping(), report["config"], "config")
    if config is not None:
        if type(config) is not RadixCacheConfig:
            raise TypeError("config must be RadixCacheConfig")
        _require(config == embedded, "report was not built from this config")
    _require(
        report["config_sha256"] == _digest(report["config"]),
        "config_sha256 does not match the config",
    )
    raw = report["config"]
    _check_reference(report["references"], raw)
    if reference is not None:
        _compare(
            dict(reference), report["references"]["workloads"], "references.workloads"
        )
    _compare(rule_mapping(), report["rules"], "rules")
    content = report["references"]["workloads"]["content"]
    try:
        # The Day 87 loader bounds the work before the runs start.
        parse_day87_config(content)
        cache = content["cache"]
        requests = _requests(cache)
    except (KeyError, TypeError, ValueError) as error:
        raise RadixCacheVerificationError(
            f"the embedded Day 87 config cannot feed the runs: {error}"
        ) from error
    cold = {name: _cold(requests[name]) for name in _WORKLOADS}
    example = _expected_example()
    _compare(example, report["tree_example"], "tree_example")
    cases = _expected_cases()
    _compare(cases, report["cases"], "cases")
    _compare(
        [f"block-{_CASE_SIZE}", "radix-finish", "radix-prefill"],
        report["case_sides"],
        "case_sides",
    )
    compare = _check_compare(cache, report["compare"], requests, cold)
    schedule = _check_schedule(raw, cache, report["schedule"], requests, cold)
    _compare(
        _expected_summary(example, cases, compare, schedule),
        report["summary"],
        "summary",
    )
    try:
        rebuilt = seal_report(build_report(embedded, report["references"]["workloads"]))
    except PrefixCacheError as error:
        # The sections above have none of the lab's loader checks, so a crafted
        # report can match them and still fail here. It was read, so this is a
        # rejection, not an invalid input.
        raise RadixCacheVerificationError(
            f"the embedded config and reference do not rebuild the report: {error}"
        ) from error
    _require(
        canonical_json_bytes(rebuilt) == canonical_json_bytes(dict(report)),
        "report differs from a fresh build of its config",
    )
    return embedded


def verify_report(
    report: object,
    *,
    config: RadixCacheConfig | None = None,
    reference: Mapping | None = None,
) -> RadixCacheConfig:
    """Return the report's config only if every field reproduces.

    With ``config`` and ``reference`` from the files, the report must also
    come from that config and embed that exact Day 87 config.
    """

    if not isinstance(report, Mapping) or set(report) != _REPORT_FIELDS:
        raise RadixCacheVerificationError("report fields do not match the schema")
    try:
        return _verify(report, config, reference)
    except KernelLaunchVerificationError as error:
        raise RadixCacheVerificationError(str(error)) from error


def load_report(
    path: Path,
    *,
    config: RadixCacheConfig | None = None,
    reference: Mapping | None = None,
) -> dict[str, object]:
    """Load canonical report bytes and verify every field.

    A file that cannot be read raises ``RadixCacheError``. A file that was
    read but is not a canonical, reproducible report raises
    ``RadixCacheVerificationError``.
    """

    try:
        payload = read_bounded(path, limit=MAX_REPORT_BYTES, label="report")
    except KernelLaunchError as error:
        raise RadixCacheError(str(error)) from error
    try:
        report = loads_strict(payload, label="report")
    except KernelLaunchError as error:
        raise RadixCacheVerificationError(str(error)) from error
    _require(type(report) is dict, "report must be a JSON object")
    _require(
        payload == canonical_json_bytes(report) + b"\n",
        "report bytes are not canonical JSON",
    )
    verify_report(report, config=config, reference=reference)
    return report
