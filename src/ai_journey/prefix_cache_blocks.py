"""Exact automatic prefix caching over fixed-size KV blocks, as vLLM documents it.

The vLLM design page "Automatic Prefix Caching"
(https://docs.vllm.ai/en/latest/design/prefix_caching/, source file
``docs/design/prefix_caching.md`` at vLLM commit 155488d8) keys each full KV
block by a hash of its parent block's key and its own token ids, so one key
names the whole prefix through that block. The page names four structures.
This pool keeps the first three, and ``prefix_cache_lifecycle`` keeps the
fourth:

* a block pool that holds every block from the start;
* a free queue in LRU order: an allocation pops the head, and a finished
  request appends its blocks to the tail in reverse order, so its last
  block, which hashes the most tokens, goes first;
* a map from a key to the blocks that hold it, where a lookup takes the
  first block. The page does not say which block a lookup takes, but
  ``get_cached_block`` in ``vllm/v1/core/block_pool.py`` at the same commit
  returns the first one when blocks are duplicated;
* a map from each request to its blocks: the block table of each live
  request in ``prefix_cache_lifecycle``.

Each block also has a reference count, as the page's ``KVCacheBlock`` has:
the number of requests that use it.

Only full blocks get a key. A block whose count falls to zero stays in the
free queue and, if it has a key, in the map: it is a cached free block that
a later request can hit until an allocation pops it and evicts its key.
Eviction reaches only the free queue, so it never removes a block in use.

The key is SHA-256 over canonical JSON of [parent key, token ids], which any
Python reproduces. vLLM's default sha256 hashes a pickle instead, which the
page says may change across Python or vLLM versions.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256

MAX_BLOCKS = 1 << 20
MAX_BLOCK_SIZE = 1024
MAX_TOKEN_ID = (1 << 31) - 1
KEY_LENGTH = 64


class PrefixCacheError(ValueError):
    """Raised when a prefix cache input or operation breaks the cache contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PrefixCacheError(message)


def require_int(value: object, name: str, low: int, high: int) -> int:
    """Return ``value`` if it is an integer in [low, high]; a bool is refused."""

    require(
        type(value) is int and low <= value <= high,
        f"{name} must be an integer in [{low}, {high}]",
    )
    return value


def require_tokens(value: object, name: str = "tokens") -> tuple[int, ...]:
    """Return ``value`` if it is a tuple of token ids in [0, MAX_TOKEN_ID]."""

    require(
        type(value) is tuple
        and all(type(token) is int and 0 <= token <= MAX_TOKEN_ID for token in value),
        f"{name} must be a tuple of token ids in [0, {MAX_TOKEN_ID}]",
    )
    return value


def _key(parent: str | None, tokens: tuple[int, ...]) -> str:
    payload = json.dumps([parent, list(tokens)], separators=(",", ":"))
    return sha256(payload.encode("ascii")).hexdigest()


def block_key(parent: str | None, tokens: tuple[int, ...]) -> str:
    """Return the chained key of one full block: SHA-256 of [parent key, token ids].

    The first block has no parent. Each key covers its parent's key, so two
    blocks share a key only when every token before them and in them matches.
    """

    require(
        parent is None or (type(parent) is str and len(parent) == KEY_LENGTH),
        "parent must be None or a block key",
    )
    require(bool(require_tokens(tokens)), "a block key needs at least one token")
    return _key(parent, tokens)


def prefix_keys(tokens: tuple[int, ...], block_size: int) -> tuple[str, ...]:
    """Return the keys of every full block of a token sequence, in order.

    A partial last block gets no key, because only full blocks are cached.
    """

    require_tokens(tokens)
    require_int(block_size, "block_size", 1, MAX_BLOCK_SIZE)
    keys: list[str] = []
    parent: str | None = None
    for start in range(0, len(tokens) - block_size + 1, block_size):
        parent = _key(parent, tokens[start : start + block_size])
        keys.append(parent)
    return tuple(keys)


class _Block:
    __slots__ = ("block_id", "ref_count", "key", "parent", "tokens", "kv")

    def __init__(self, block_id: int) -> None:
        self.block_id = block_id
        self.ref_count = 0
        self.key: str | None = None
        self.parent: str | None = None
        self.tokens: list[int] = []
        self.kv: list[bytes] = []


@dataclass(frozen=True)
class BlockState:
    """A read-only view of one block, so traces and tests cannot change the pool."""

    block_id: int
    ref_count: int
    key: str | None
    tokens: tuple[int, ...]


class BlockPool:
    """Every KV block, the LRU free queue, the key map and the reference counts.

    The pool moves blocks between the free queue and use, and between keyed
    and unkeyed. It does not choose which tokens a block holds: the request
    lifecycle in ``prefix_cache_lifecycle`` does that. Every refused step
    raises PrefixCacheError and leaves the pool as it was.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        require_int(num_blocks, "num_blocks", 1, MAX_BLOCKS)
        require_int(block_size, "block_size", 1, MAX_BLOCK_SIZE)
        self._block_size = block_size
        self._blocks = [_Block(index) for index in range(num_blocks)]
        # An OrderedDict is a doubly linked list: it pops the head, appends at
        # the tail and removes from the middle in O(1), as the page needs.
        self._free: OrderedDict[int, None] = OrderedDict(
            (index, None) for index in range(num_blocks)
        )
        self._cached: dict[str, dict[int, None]] = {}
        self._used = 0
        self.evictions = 0
        self.duplicates = 0
        self.peak_used = 0

    @property
    def num_blocks(self) -> int:
        return len(self._blocks)

    @property
    def block_size(self) -> int:
        return self._block_size

    def free_count(self) -> int:
        return len(self._free)

    def used_count(self) -> int:
        return self._used

    def free_queue(self) -> tuple[int, ...]:
        """Return the free blocks from the head, which goes first, to the tail."""

        return tuple(self._free)

    def cached_map(self) -> dict[str, tuple[int, ...]]:
        """Return a copy of the key map, each key with its blocks, first one first."""

        return {key: tuple(holders) for key, holders in self._cached.items()}

    def _block(self, block_id: object) -> _Block:
        require_int(block_id, "block_id", 0, len(self._blocks) - 1)
        return self._blocks[block_id]

    def state(self, block_id: int) -> BlockState:
        block = self._block(block_id)
        return BlockState(block_id, block.ref_count, block.key, tuple(block.tokens))

    def ref_count(self, block_id: int) -> int:
        return self._block(block_id).ref_count

    def key(self, block_id: int) -> str | None:
        return self._block(block_id).key

    def slot(self, block_id: int, offset: int) -> tuple[int, bytes]:
        """Return the token and the KV stand-in that one slot of a block holds."""

        block = self._block(block_id)
        require_int(offset, "offset", 0, len(block.tokens) - 1)
        return block.tokens[offset], block.kv[offset]

    def kv(self, block_id: int) -> tuple[bytes, ...]:
        return tuple(self._block(block_id).kv)

    def lookup(self, key: str) -> int | None:
        """Return the first block that holds ``key``, or None on a miss."""

        holders = self._cached.get(key)
        return next(iter(holders)) if holders else None

    def _note_peak(self) -> None:
        self.peak_used = max(self.peak_used, self._used)

    def touch(self, block_ids: Iterable[int]) -> None:
        """Add one reference to each cached block that a new request hits.

        A block at count zero leaves the free queue first, so no allocation
        can pop it and evict it while the request uses it.
        """

        blocks = [self._block(block_id) for block_id in block_ids]
        require(
            all(block.key is not None for block in blocks),
            "only a cached block can be touched",
        )
        require(
            len({block.block_id for block in blocks}) == len(blocks),
            "a request cannot touch one block twice",
        )
        for block in blocks:
            if block.ref_count == 0:
                del self._free[block.block_id]
                self._used += 1
            block.ref_count += 1
        self._note_peak()

    def _drop_key(self, block: _Block) -> None:
        holders = self._cached[block.key]
        del holders[block.block_id]
        if not holders:
            del self._cached[block.key]
        block.key = None
        block.parent = None
        self.evictions += 1

    def allocate(self, count: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Pop ``count`` blocks from the head of the free queue for one request.

        A popped block that still has a key is a cached free block: its key
        is evicted, so no later request can hit it. Return the allocated
        blocks and the evicted ones.
        """

        require_int(count, "count", 0, MAX_BLOCKS)
        require(
            count <= len(self._free),
            f"cannot allocate {count} blocks: {len(self._free)} are free",
        )
        allocated: list[int] = []
        evicted: list[int] = []
        for _ in range(count):
            block_id, _ = self._free.popitem(last=False)
            block = self._blocks[block_id]
            if block.key is not None:
                self._drop_key(block)
                evicted.append(block_id)
            block.tokens.clear()
            block.kv.clear()
            block.ref_count = 1
            self._used += 1
            allocated.append(block_id)
        self._note_peak()
        return tuple(allocated), tuple(evicted)

    def write(self, block_id: int, token: int, kv: bytes) -> None:
        """Append one token and its KV stand-in to a block that one request owns.

        A keyed block is shared or shareable, so it never changes. Only a
        partial block with one reference and no key takes a write.
        """

        block = self._block(block_id)
        require(
            block.ref_count == 1 and block.key is None,
            "only the sole owner of an uncached block can write it",
        )
        require(len(block.tokens) < self._block_size, "the block is full")
        require(
            type(token) is int and 0 <= token <= MAX_TOKEN_ID,
            "token must be a token id",
        )
        require(type(kv) is bytes and len(kv) > 0, "kv must be nonempty bytes")
        block.tokens.append(token)
        block.kv.append(kv)

    def cache(self, block_id: int, parent: str | None) -> str:
        """Give a full block its chained key and add it to the map.

        If the map already holds the key, the block becomes a duplicate. vLLM
        keeps such a block until it is freed, because its block table is
        append-only. The pool counts it and keeps both.
        """

        block = self._block(block_id)
        require(
            block.ref_count >= 1 and block.key is None,
            "only an uncached block in use can be cached",
        )
        require(len(block.tokens) == self._block_size, "only a full block is cached")
        require(
            parent is None or (type(parent) is str and len(parent) == KEY_LENGTH),
            "parent must be None or a block key",
        )
        key = _key(parent, tuple(block.tokens))
        holders = self._cached.setdefault(key, {})
        if holders:
            self.duplicates += 1
        holders[block_id] = None
        block.key = key
        block.parent = parent
        return key

    def release(self, ordered_ids: Iterable[int]) -> tuple[int, ...]:
        """Drop one reference from each block, first block first.

        A block that reaches zero joins the tail of the free queue in the
        given order and keeps its key. Return the blocks that became free.
        """

        blocks = [self._block(block_id) for block_id in ordered_ids]
        require(
            len({block.block_id for block in blocks}) == len(blocks),
            "a request cannot release one block twice",
        )
        require(
            all(block.ref_count >= 1 for block in blocks),
            "cannot release a block that is free",
        )
        freed: list[int] = []
        for block in blocks:
            block.ref_count -= 1
            if block.ref_count == 0:
                self._free[block.block_id] = None
                self._used -= 1
                freed.append(block.block_id)
        return tuple(freed)

    def evict(self, count: int) -> tuple[int, ...]:
        """Drop the keys of up to ``count`` cached free blocks, from the LRU head.

        The blocks stay in the free queue in place, now without a key. A block
        in use is never in the free queue, so this cannot reach one.
        """

        require_int(count, "count", 0, MAX_BLOCKS)
        chosen: list[_Block] = []
        for block_id in self._free:
            if len(chosen) == count:
                break
            block = self._blocks[block_id]
            if block.key is not None:
                chosen.append(block)
        for block in chosen:
            self._drop_key(block)
        return tuple(block.block_id for block in chosen)

    def check(self) -> None:
        """Raise PrefixCacheError if the pool breaks any of its invariants.

        Each block is free exactly when its count is zero, the free queue
        repeats no block, every keyed block is full and in the map under the
        key of its parent and tokens, and the map holds only keyed blocks.
        """

        used = 0
        for block in self._blocks:
            require(
                block.ref_count >= 0, f"block {block.block_id} has a negative count"
            )
            require(
                (block.ref_count == 0) == (block.block_id in self._free),
                f"block {block.block_id}: its count disagrees with the free queue",
            )
            used += block.ref_count > 0
            require(
                len(block.tokens) == len(block.kv) <= self._block_size,
                f"block {block.block_id} holds more slots than it has",
            )
            if block.key is not None:
                require(
                    len(block.tokens) == self._block_size,
                    f"cached block {block.block_id} is not full",
                )
                require(
                    block.block_id in self._cached.get(block.key, {}),
                    f"cached block {block.block_id} is missing from the map",
                )
                require(
                    block.key == _key(block.parent, tuple(block.tokens)),
                    f"block {block.block_id}: its key is not its parent and tokens",
                )
        require(used == self._used, "the used block count drifted")
        require(len(self._free) + used == len(self._blocks), "a block went missing")
        for key, holders in self._cached.items():
            require(bool(holders), "the map holds a key with no block")
            for block_id in holders:
                require(
                    self._blocks[block_id].key == key,
                    f"the map names block {block_id} under a key it lacks",
                )
        require(self.peak_used >= used, "the peak is below the current use")
