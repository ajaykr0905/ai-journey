"""One closed-loop run of the Day 87 workloads on either cache, in either order.

The loop keeps the run rule of ``prefix_cache_workload.run_workload``. Each
step admits waiting requests that may start, up to ``max_running``, until
one does not fit. Then every running request decodes one token. A request
fits only when the cache can cover its whole life after what the running
requests still need, so no decode lacks a slot and nothing is preempted.
Two parts are new:

* a side adapts one cache to the loop: the Day 87 block cache counts in
  blocks, and the radix cache of ``radix_cache_tree`` counts in tokens;
* an order picks which waiting requests a step tries first. ``fcfs`` keeps
  arrival order. ``lspf`` is the longest-shared-prefix-first order of
  Section 3 of the SGLang paper: it sorts by the hit that each request would
  get now, longest first, and keeps arrival order on a tie. As Algorithm 1
  does, a step sorts once, before it admits anyone.

With ``fcfs`` on the block cache, a run gives every count of
``run_workload``. The tests hold that for each run of the Day 87 grid.

Each side also counts its peak of cached tokens: the tokens whose KV the
pool holds for use or reuse. For blocks, those are the tokens in blocks in
use and in cached free blocks. A freed partial block holds no key, so its
tokens leave the count. For the radix cache, those are the tree tokens and
the private tokens of running requests.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from types import MappingProxyType

from .matmul_model_traffic import ratio_mapping
from .prefix_cache_lifecycle import KVCacheManager, Prompt
from .prefix_cache_workload import (
    MAX_RUNNING,
    WORKLOAD_NAMES,
    RequestSpec,
    _check_requests,
    content_digest,
)
from .radix_cache_tree import (
    INSERT_RULES,
    MAX_CAPACITY,
    RadixCacheManager,
    require,
    require_count,
)

ORDERS = ("fcfs", "lspf")
CACHE_KINDS = ("block", "radix")
MAX_BLOCK_SIZE = 1024


def _blocks(tokens: int, size: int) -> int:
    return -(-tokens // size)


class BlockSide:
    """The Day 87 block cache, seen by the loop in blocks."""

    kind = "block"

    def __init__(self, cache_tokens: int, block_size: int) -> None:
        require_count(block_size, "block_size", 1, MAX_BLOCK_SIZE)
        require_count(cache_tokens, "cache_tokens", block_size, MAX_CAPACITY)
        require(cache_tokens % block_size == 0, "cache_tokens must be whole blocks")
        self.block_size = block_size
        self.cache_tokens = cache_tokens
        self.manager = KVCacheManager(cache_tokens // block_size, block_size)
        self._prompts: dict[str, Prompt] = {}
        self._life: dict[str, int] = {}
        self.hits: dict[str, int] = {}
        self._resident = 0
        self.peak_cached = 0

    @property
    def label(self) -> str:
        return f"block-{self.block_size}"

    def _prompt(self, spec: RequestSpec) -> Prompt:
        prompt = self._prompts.get(spec.request_id)
        if prompt is None:
            prompt = self._prompts[spec.request_id] = Prompt(
                spec.prompt, self.block_size
            )
        return prompt

    def hit(self, spec: RequestSpec) -> int:
        return len(self.manager.plan(self._prompt(spec)).hit_blocks) * self.block_size

    def later(self, spec: RequestSpec) -> int:
        size = self.block_size
        return _blocks(spec.total_tokens, size) - _blocks(len(spec.prompt), size)

    def fits(self, spec: RequestSpec, reserved: int) -> bool:
        need = self.manager.plan(self._prompt(spec)).needed_free + self.later(spec)
        return need + reserved <= self.manager.pool.free_count()

    def remaining(self, request_id: str) -> int:
        return self._life[request_id] - len(self.manager.block_table(request_id))

    def _peak(self) -> None:
        self.peak_cached = max(self.peak_cached, self._resident)

    def admit(self, spec: RequestSpec) -> None:
        done = self.manager.admit(spec.request_id, self._prompt(spec))
        self.hits[spec.request_id] = done.hit_tokens
        self._life[spec.request_id] = _blocks(spec.total_tokens, self.block_size)
        # An evicted block was a full cached free block; a hit adds no tokens.
        self._resident += done.computed_tokens - len(done.evicted) * self.block_size
        self._peak()

    def decode(self, request_id: str, token: int) -> None:
        done = self.manager.decode(request_id, token)
        self._resident += 1 - len(done.evicted) * self.block_size
        self._peak()

    def finish(self, request_id: str) -> bytes:
        digest = sha256(b"".join(self.manager.kv_content(request_id))).digest()
        pool = self.manager.pool
        done = self.manager.finish(request_id)
        for block_id in done.freed:
            if pool.key(block_id) is None:
                self._resident -= len(pool.state(block_id).tokens)
        del self._life[request_id]
        return digest

    def scan_resident(self) -> int:
        """Count the cached tokens block by block, to check the running count."""

        pool = self.manager.pool
        return sum(
            len(state.tokens)
            for state in map(pool.state, range(pool.num_blocks))
            if state.ref_count > 0 or state.key is not None
        )

    def counts(self) -> dict[str, int]:
        stats = self.manager.stats()
        return {
            "prompt_tokens": stats.query_tokens,
            "hit_tokens": stats.hit_tokens,
            "computed_prefill_tokens": stats.computed_prefill_tokens,
            "decode_tokens": stats.decode_tokens,
            "peak_used_slots": stats.peak_used_blocks * self.block_size,
            "peak_cached_tokens": self.peak_cached,
            "evictions": stats.evictions,
            "evicted_tokens": stats.evictions * self.block_size,
            "duplicates": stats.duplicates,
            "splits": 0,
        }


class RadixSide:
    """The radix cache of ``radix_cache_tree``, seen by the loop in tokens."""

    kind = "radix"

    def __init__(self, cache_tokens: int, insert_rule: str) -> None:
        require_count(cache_tokens, "cache_tokens", 1, MAX_CAPACITY)
        require(insert_rule in INSERT_RULES, f"insert_rule must be in {INSERT_RULES}")
        self.cache_tokens = cache_tokens
        self.insert_rule = insert_rule
        self.manager = RadixCacheManager(cache_tokens, insert_rule)
        self._left: dict[str, int] = {}
        self.hits: dict[str, int] = {}

    @property
    def label(self) -> str:
        return f"radix-{self.insert_rule}"

    def hit(self, spec: RequestSpec) -> int:
        return self.manager.plan(spec.prompt).hit_tokens

    def later(self, spec: RequestSpec) -> int:
        return len(spec.output)

    def fits(self, spec: RequestSpec, reserved: int) -> bool:
        plan = self.manager.plan(spec.prompt)
        need = plan.computed_tokens + len(spec.output)
        return need + reserved <= self.manager.available_tokens(plan)

    def remaining(self, request_id: str) -> int:
        return self._left[request_id]

    def admit(self, spec: RequestSpec) -> None:
        done = self.manager.admit(spec.request_id, spec.prompt)
        self.hits[spec.request_id] = done.hit_tokens
        self._left[spec.request_id] = len(spec.output)

    def decode(self, request_id: str, token: int) -> None:
        self.manager.decode(request_id, token)
        self._left[request_id] -= 1

    def finish(self, request_id: str) -> bytes:
        digest = sha256(b"".join(self.manager.kv_content(request_id))).digest()
        self.manager.finish(request_id)
        del self._left[request_id]
        return digest

    def counts(self) -> dict[str, int]:
        stats = self.manager.stats()
        return {
            "prompt_tokens": stats.query_tokens,
            "hit_tokens": stats.hit_tokens,
            "computed_prefill_tokens": stats.computed_prefill_tokens,
            "decode_tokens": stats.decode_tokens,
            "peak_used_slots": stats.peak_used_tokens,
            "peak_cached_tokens": stats.peak_cached_tokens,
            "evictions": stats.evicted_nodes,
            "evicted_tokens": stats.evicted_tokens,
            "duplicates": stats.duplicate_tokens,
            "splits": stats.splits,
        }


Side = BlockSide | RadixSide


def make_side(cache: str, cache_tokens: int) -> Side:
    """Build a side from its label: "block-<size>" or "radix-<insert rule>"."""

    require(type(cache) is str and "-" in cache, "cache must be a side label")
    kind, _, value = cache.partition("-")
    if kind == "block":
        require(value.isdigit() and value == str(int(value)), "bad block size")
        return BlockSide(cache_tokens, int(value))
    require(kind == "radix", f"cache kind must be one of {CACHE_KINDS}")
    return RadixSide(cache_tokens, value)


@dataclass(frozen=True)
class RunRecord:
    """The counts of one workload on one side in one order, and its KV digest.

    ``waits`` gives the wait of each request in steps. The mapping of a run
    keeps only their largest and their total.
    """

    workload: str
    cache: str
    order: str
    cache_tokens: int
    max_running: int
    requests: int
    steps: int
    admission_waits: int
    counts: Mapping[str, int]
    max_wait_steps: int
    total_wait_steps: int
    kv_sha256: str
    waits: Mapping[str, int]

    @property
    def hit_rate(self) -> Fraction:
        prompt = self.counts["prompt_tokens"]
        return Fraction(self.counts["hit_tokens"], prompt) if prompt else Fraction(0)

    def to_mapping(self) -> dict[str, object]:
        return {
            "workload": self.workload,
            "cache": self.cache,
            "order": self.order,
            "cache_tokens": self.cache_tokens,
            "max_running": self.max_running,
            "requests": self.requests,
            "steps": self.steps,
            "admission_waits": self.admission_waits,
            **self.counts,
            "hit_rate": ratio_mapping(self.hit_rate),
            "max_wait_steps": self.max_wait_steps,
            "total_wait_steps": self.total_wait_steps,
            "kv_content_sha256": self.kv_sha256,
        }


def run_requests(
    requests: tuple[RequestSpec, ...],
    side: Side,
    *,
    workload: str,
    order: str,
    max_running: int,
) -> RunRecord:
    """Serve ``requests`` on ``side`` and return the counts of the run.

    A request may start at step 0, or in the step after the request that it
    waits for finishes. Its wait is the steps from then to its admission.
    """

    specs = _check_requests(requests)
    require(type(workload) is str and bool(workload), "workload must be a name")
    require(order in ORDERS, f"order must be one of {ORDERS}")
    require(isinstance(side, (BlockSide, RadixSide)), "side must be a cache side")
    require_count(max_running, "max_running", 1, MAX_RUNNING)
    waiting = list(requests)
    running: dict[str, int] = {}
    finished: dict[str, int] = {}
    waits: dict[str, int] = {}
    digests: dict[str, bytes] = {}
    steps = stalls = 0
    while waiting or running:
        ready = [
            spec for spec in waiting if spec.after is None or spec.after in finished
        ]
        if ready and len(running) < max_running:
            reserved = sum(side.remaining(name) for name in running)
            if order == "lspf":
                hits = {spec.request_id: side.hit(spec) for spec in ready}
                ready.sort(key=lambda spec: -hits[spec.request_id])
            for spec in ready:
                if len(running) >= max_running:
                    break
                if not side.fits(spec, reserved):
                    stalls += 1
                    break
                side.admit(spec)
                waiting.remove(spec)
                running[spec.request_id] = 0
                reserved += side.later(spec)
                start = 0 if spec.after is None else finished[spec.after] + 1
                waits[spec.request_id] = steps - start
        require(bool(running), "no waiting request can start: the run is stuck")
        for name in tuple(running):
            spec = specs[name]
            side.decode(name, spec.output[running[name]])
            running[name] += 1
            if running[name] == len(spec.output):
                digests[name] = side.finish(name)
                del running[name]
                finished[name] = steps
        steps += 1
    side.manager.check()
    return RunRecord(
        workload=workload,
        cache=side.label,
        order=order,
        cache_tokens=side.cache_tokens,
        max_running=max_running,
        requests=len(requests),
        steps=steps,
        admission_waits=stalls,
        counts=MappingProxyType(side.counts()),
        max_wait_steps=max(waits.values()),
        total_wait_steps=sum(waits.values()),
        kv_sha256=content_digest([digests[spec.request_id] for spec in requests]),
        waits=MappingProxyType(waits),
    )


def run_workload_on(
    requests: tuple[RequestSpec, ...],
    *,
    workload: str,
    cache: str,
    cache_tokens: int,
    order: str,
    max_running: int,
) -> RunRecord:
    """Build the side that ``cache`` names and run one Day 87 workload on it."""

    require(workload in WORKLOAD_NAMES, "unknown workload")
    return run_requests(
        requests,
        make_side(cache, cache_tokens),
        workload=workload,
        order=order,
        max_running=max_running,
    )
