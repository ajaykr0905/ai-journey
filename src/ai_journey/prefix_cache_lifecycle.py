"""The KV cache lifecycle of each request over the exact prefix cache.

A request moves its blocks through five stages, in the order that the vLLM
design page "Automatic Prefix Caching" describes:

1. allocate: look up the keys of the prompt's full blocks, touch the hits,
   and pop the other blocks from the head of the free queue, which evicts
   any key that a popped block still holds;
2. fill by prefill: compute the KV of every prompt token after the hit, and
   key each block as soon as it is full;
3. append by decode: write the KV of one token per step, take a new block
   when the last one is full, and key the block when it fills;
4. release: at finish, give the blocks back in reverse order;
5. keep as a cached free block: a released block with a key stays a hit for
   later requests until an allocation pops it or an eviction drops its key.

A hit stops short of a full match, because a request must compute at least
its last prompt token to get logits. vLLM caps the hit at prompt tokens - 1
and keeps whole blocks (``kv_cache_manager.py`` at commit 155488d8), so a
fully cached prompt of whole blocks computes its last block again. The
tokens that a hit covers are the prefill tokens that it saves.

Each slot holds a stand-in for its K and V: SHA-256 of the previous slot's
stand-in and the slot's token id, cut to 16 bytes. Like real K and V after
the first layer of a causal decoder, it changes when any earlier token
changes, so a wrong hit shows up as content that differs from a cold run.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256

from .prefix_cache_blocks import (
    MAX_BLOCK_SIZE,
    MAX_BLOCKS,
    BlockPool,
    PrefixCacheError,
    prefix_keys,
    require,
    require_int,
    require_tokens,
)

STAND_IN_BYTES = 16
MAX_REQUEST_TOKENS = 1 << 20
_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def kv_stand_in(previous: bytes, token: int) -> bytes:
    """Return the KV stand-in of one position from the one before it and its token."""

    return sha256(previous + token.to_bytes(4, "big")).digest()[:STAND_IN_BYTES]


def cold_kv(tokens: tuple[int, ...]) -> tuple[bytes, ...]:
    """Return the stand-ins that a run with no cache computes for every position."""

    require_tokens(tokens)
    previous = b""
    stand_ins = []
    for token in tokens:
        previous = kv_stand_in(previous, token)
        stand_ins.append(previous)
    return tuple(stand_ins)


def require_request_id(value: object) -> str:
    require(
        type(value) is str and _REQUEST_ID.fullmatch(value) is not None,
        "request_id must be a bounded identifier",
    )
    return value


@dataclass(frozen=True)
class Prompt:
    """A checked prompt and the keys of its full blocks, worked out once.

    A request that waits for blocks is planned again at every step, so a
    caller that keeps its Prompt does not hash the same blocks each time.
    """

    tokens: tuple[int, ...]
    block_size: int
    keys: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        require_tokens(self.tokens, "prompt")
        require(
            1 <= len(self.tokens) <= MAX_REQUEST_TOKENS,
            f"a prompt must hold 1 to {MAX_REQUEST_TOKENS} tokens",
        )
        require_int(self.block_size, "block_size", 1, MAX_BLOCK_SIZE)
        object.__setattr__(self, "keys", prefix_keys(self.tokens, self.block_size))


@dataclass(frozen=True)
class AdmissionPlan:
    """What admitting one prompt would take, before anything changes.

    ``needed_free`` counts the new blocks plus the hit blocks that sit in the
    free queue, because a touch takes those out of it too.
    """

    hit_blocks: tuple[int, ...]
    keys: tuple[str, ...]
    new_blocks: int
    free_hits: int

    @property
    def needed_free(self) -> int:
        return self.new_blocks + self.free_hits


@dataclass(frozen=True)
class Admission:
    """The allocate and prefill stages of one request, as they happened."""

    request_id: str
    prompt_tokens: int
    hit_blocks: tuple[int, ...]
    hit_tokens: int
    computed_tokens: int
    new_blocks: tuple[int, ...]
    evicted: tuple[int, ...]
    cached: tuple[int, ...]

    @property
    def block_table(self) -> tuple[int, ...]:
        return self.hit_blocks + self.new_blocks


@dataclass(frozen=True)
class DecodeStep:
    """One appended token: its block, a new block if it took one, and caching."""

    request_id: str
    position: int
    block: int
    allocated: bool
    evicted: tuple[int, ...]
    cached: bool


@dataclass(frozen=True)
class Release:
    """The release stage: the order given back and the blocks that became free."""

    request_id: str
    order: tuple[int, ...]
    freed: tuple[int, ...]
    cached_free: tuple[int, ...]


@dataclass(frozen=True)
class CacheStats:
    """Token and block counts of one cache over its whole run.

    ``query_tokens`` and ``hit_tokens`` follow vLLM's prefix cache stats:
    the prompt tokens looked up and the tokens that a hit covered.
    """

    requests: int
    query_tokens: int
    hit_tokens: int
    computed_prefill_tokens: int
    decode_tokens: int
    evictions: int
    duplicates: int
    peak_used_blocks: int
    peak_logical_blocks: int

    @property
    def hit_rate(self) -> Fraction:
        """Return hit tokens over prompt tokens, or zero before any prompt."""

        if self.query_tokens == 0:
            return Fraction(0)
        return Fraction(self.hit_tokens, self.query_tokens)


class _Request:
    __slots__ = ("tokens", "table", "last")

    def __init__(self, tokens: list[int], table: list[int], last: bytes) -> None:
        self.tokens = tokens
        self.table = table
        self.last = last


class KVCacheManager:
    """The prefix cache that live requests share, stage by stage.

    Every refused step raises PrefixCacheError before it changes anything.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        require_int(num_blocks, "num_blocks", 1, MAX_BLOCKS)
        require_int(block_size, "block_size", 1, MAX_BLOCK_SIZE)
        self._pool = BlockPool(num_blocks, block_size)
        self._live: dict[str, _Request] = {}
        self._requests = 0
        self._query = 0
        self._hits = 0
        self._decoded = 0
        self._logical = 0
        self._peak_logical = 0

    @property
    def pool(self) -> BlockPool:
        return self._pool

    @property
    def block_size(self) -> int:
        return self._pool.block_size

    def live(self) -> tuple[str, ...]:
        """Return the live requests in admission order."""

        return tuple(self._live)

    def _request(self, request_id: str) -> _Request:
        require(request_id in self._live, f"request {request_id!r} is not live")
        return self._live[request_id]

    def block_table(self, request_id: str) -> tuple[int, ...]:
        return tuple(self._request(request_id).table)

    def tokens(self, request_id: str) -> tuple[int, ...]:
        return tuple(self._request(request_id).tokens)

    def kv_content(self, request_id: str) -> tuple[bytes, ...]:
        """Return the KV stand-ins that a request reads through its block table."""

        content: list[bytes] = []
        for block_id in self._request(request_id).table:
            content.extend(self._pool.kv(block_id))
        return tuple(content)

    def stats(self) -> CacheStats:
        return CacheStats(
            requests=self._requests,
            query_tokens=self._query,
            hit_tokens=self._hits,
            computed_prefill_tokens=self._query - self._hits,
            decode_tokens=self._decoded,
            evictions=self._pool.evictions,
            duplicates=self._pool.duplicates,
            peak_used_blocks=self._pool.peak_used,
            peak_logical_blocks=self._peak_logical,
        )

    def _grow_logical(self, count: int) -> None:
        self._logical += count
        self._peak_logical = max(self._peak_logical, self._logical)

    def _prompt(self, prompt: tuple[int, ...] | Prompt) -> Prompt:
        if type(prompt) is Prompt:
            require(
                prompt.block_size == self.block_size,
                "the prompt was keyed for another block size",
            )
            return prompt
        return Prompt(prompt, self.block_size)

    def plan(self, prompt: tuple[int, ...] | Prompt) -> AdmissionPlan:
        """Return the hits and the blocks that admitting ``prompt`` needs now."""

        prepared = self._prompt(prompt)
        size = self.block_size
        keys = prepared.keys
        hits: list[int] = []
        for key in keys[: (len(prepared.tokens) - 1) // size]:
            block_id = self._pool.lookup(key)
            if block_id is None:
                break
            hits.append(block_id)
        free_hits = sum(self._pool.ref_count(block_id) == 0 for block_id in hits)
        return AdmissionPlan(
            hit_blocks=tuple(hits),
            keys=keys,
            new_blocks=-(-len(prepared.tokens) // size) - len(hits),
            free_hits=free_hits,
        )

    def admit(self, request_id: str, prompt: tuple[int, ...] | Prompt) -> Admission:
        """Allocate blocks for one prompt and fill them by prefill."""

        require_request_id(request_id)
        require(request_id not in self._live, f"request {request_id!r} is live")
        prepared = self._prompt(prompt)
        prompt = prepared.tokens
        plan = self.plan(prepared)
        require(
            plan.needed_free <= self._pool.free_count(),
            f"admission needs {plan.needed_free} free blocks and "
            f"{self._pool.free_count()} are free",
        )
        size = self.block_size
        self._pool.touch(plan.hit_blocks)
        new_blocks, evicted = self._pool.allocate(plan.new_blocks)
        table = [*plan.hit_blocks, *new_blocks]
        hit_tokens = len(plan.hit_blocks) * size
        previous = (
            self._pool.slot(plan.hit_blocks[-1], size - 1)[1]
            if plan.hit_blocks
            else b""
        )
        cached: list[int] = []
        for position in range(hit_tokens, len(prompt)):
            block_id = table[position // size]
            previous = kv_stand_in(previous, prompt[position])
            self._pool.write(block_id, prompt[position], previous)
            if (position + 1) % size == 0:
                index = position // size
                key = self._pool.cache(
                    block_id, plan.keys[index - 1] if index else None
                )
                require(key == plan.keys[index], "a filled block lost its prefix key")
                cached.append(block_id)
        self._live[request_id] = _Request(list(prompt), table, previous)
        self._requests += 1
        self._query += len(prompt)
        self._hits += hit_tokens
        self._grow_logical(len(table))
        return Admission(
            request_id=request_id,
            prompt_tokens=len(prompt),
            hit_blocks=plan.hit_blocks,
            hit_tokens=hit_tokens,
            computed_tokens=len(prompt) - hit_tokens,
            new_blocks=new_blocks,
            evicted=evicted,
            cached=tuple(cached),
        )

    def decode(self, request_id: str, token: int) -> DecodeStep:
        """Append the KV of one output token, taking a new block if the last is full."""

        request = self._request(request_id)
        require_tokens((token,), "token")
        size = self.block_size
        position = len(request.tokens)
        require(position < MAX_REQUEST_TOKENS, "the request is at its token limit")
        evicted: tuple[int, ...] = ()
        allocated = position % size == 0
        if allocated:
            (block_id,), evicted = self._pool.allocate(1)
            request.table.append(block_id)
            self._grow_logical(1)
        block_id = request.table[-1]
        stand_in = kv_stand_in(request.last, token)
        self._pool.write(block_id, token, stand_in)
        request.tokens.append(token)
        request.last = stand_in
        cached = len(request.tokens) % size == 0
        if cached:
            index = len(request.table) - 1
            parent = self._pool.key(request.table[index - 1]) if index else None
            self._pool.cache(block_id, parent)
        self._decoded += 1
        return DecodeStep(request_id, position, block_id, allocated, evicted, cached)

    def finish(self, request_id: str) -> Release:
        """Release a request's blocks in reverse order; keyed ones stay cached."""

        request = self._request(request_id)
        order = tuple(reversed(request.table))
        freed = self._pool.release(order)
        del self._live[request_id]
        self._logical -= len(order)
        return Release(
            request_id=request_id,
            order=order,
            freed=freed,
            cached_free=tuple(
                block_id for block_id in freed if self._pool.key(block_id) is not None
            ),
        )

    def evict(self, count: int) -> tuple[int, ...]:
        """Drop the keys of up to ``count`` cached free blocks, oldest first."""

        return self._pool.evict(count)

    def check(self, *, content: bool = False) -> None:
        """Raise PrefixCacheError if any invariant of the cache or a request fails.

        The pool must pass its own check. Each block's count must equal the
        live requests whose tables hold it. Each table must cover its tokens
        in whole blocks, hold those tokens, and key every full block by the
        request's own prefix. With ``content``, every request must read the
        same KV stand-ins as a cold run of its tokens.
        """

        self._pool.check()
        size = self.block_size
        holders = Counter(
            block_id for request in self._live.values() for block_id in request.table
        )
        for block_id in range(self._pool.num_blocks):
            require(
                self._pool.ref_count(block_id) == holders[block_id],
                f"block {block_id}: its count is not the number of its holders",
            )
        logical = 0
        for request_id, request in self._live.items():
            tokens = tuple(request.tokens)
            keys = prefix_keys(tokens, size)
            require(
                len(request.table) == -(-len(tokens) // size)
                and len(set(request.table)) == len(request.table),
                f"{request_id}: the block table does not cover its tokens",
            )
            logical += len(request.table)
            for index, block_id in enumerate(request.table):
                state = self._pool.state(block_id)
                require(
                    state.tokens == tokens[index * size : (index + 1) * size],
                    f"{request_id}: block {block_id} holds other tokens",
                )
                expected = keys[index] if index < len(keys) else None
                require(
                    state.key == expected,
                    f"{request_id}: block {block_id} has the wrong key",
                )
            if content:
                require(
                    self.kv_content(request_id) == cold_kv(tokens),
                    f"{request_id}: its KV differs from a cold run",
                )
        require(logical == self._logical, "the logical block count drifted")
        require(self._peak_logical >= logical, "the logical peak is below the use")
        stats = self.stats()
        require(
            stats.hit_tokens + stats.computed_prefill_tokens == stats.query_tokens
            and stats.hit_tokens % size == 0,
            "hit and computed tokens do not add up to the prompt tokens",
        )


@dataclass(frozen=True)
class DesignStep:
    """One step of the vLLM design page example, as the lab replays it."""

    time: int
    operation: str
    request_id: str | None
    tokens: tuple[int, ...]
    count: int
    from_page: bool


# The page's example uses block size 4 and 10 blocks. Request 0 has 15 prompt
# tokens and decodes 2. Request 1 has 14 prompt tokens, and its first 10 match
# request 0. Request 2 has 29 prompt tokens, and its first 12 match request 0.
# Steps 7 and 8 are not on the page: they release request 2 and evict two
# cached free blocks, to show the last stage of the lifecycle.
DESIGN_BLOCK_SIZE = 4
DESIGN_BLOCKS = 10
_R0 = tuple(range(101, 116))
DESIGN_STEPS = (
    DesignStep(1, "admit", "r0", _R0, 0, True),
    DesignStep(2, "decode", "r0", (116, 117), 0, True),
    DesignStep(3, "admit", "r1", _R0[:10] + tuple(range(201, 205)), 0, True),
    DesignStep(4, "finish", "r0", (), 0, True),
    DesignStep(5, "finish", "r1", (), 0, True),
    DesignStep(6, "admit", "r2", _R0[:12] + tuple(range(301, 318)), 0, True),
    DesignStep(7, "finish", "r2", (), 0, False),
    DesignStep(8, "evict", None, (), 2, False),
)


@dataclass(frozen=True)
class DesignTrace:
    """One replayed design step: its result and the cache state right after it."""

    step: DesignStep
    result: object
    free_queue: tuple[int, ...]
    cached_free: tuple[int, ...]
    tables: tuple[tuple[str, tuple[int, ...]], ...]

    def table(self, request_id: str | None) -> tuple[int, ...]:
        """Return a live request's block table after the step, or () if it is gone."""

        return dict(self.tables).get(request_id, ())


def replay_design_example(
    steps: tuple[DesignStep, ...] = DESIGN_STEPS,
) -> tuple[KVCacheManager, tuple[DesignTrace, ...]]:
    """Run the design steps; return the manager and the trace of every step."""

    manager = KVCacheManager(DESIGN_BLOCKS, DESIGN_BLOCK_SIZE)
    pool = manager.pool
    trace: list[DesignTrace] = []
    for step in steps:
        if step.operation == "admit":
            result: object = manager.admit(step.request_id, step.tokens)
        elif step.operation == "decode":
            result = tuple(manager.decode(step.request_id, t) for t in step.tokens)
        elif step.operation == "finish":
            result = manager.finish(step.request_id)
        elif step.operation == "evict":
            result = manager.evict(step.count)
        else:
            raise PrefixCacheError(f"unknown design operation {step.operation!r}")
        manager.check(content=True)
        queue = pool.free_queue()
        trace.append(
            DesignTrace(
                step=step,
                result=result,
                free_queue=queue,
                cached_free=tuple(b for b in queue if pool.key(b) is not None),
                tables=tuple(
                    (name, manager.block_table(name)) for name in manager.live()
                ),
            )
        )
    return manager, tuple(trace)
