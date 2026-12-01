"""Exact paged KV block manager of the PagedAttention paper, run on the CPU.

Section 4.2 of the paper (Kwon et al., SOSP 2023) splits the KV cache of a
sequence into blocks of ``block_size`` token slots. A block table for each
sequence maps logical block i, which holds tokens i*B to i*B + B - 1, to a
physical block of a pool, so the blocks of one sequence need not be
contiguous. Here a slot holds a token id instead of key and value vectors:
memory accounting needs only which slot holds which token, and reading each
sequence back through its table checks every mapping.

Rules of this model:

* The GPU pool has ``gpu_blocks`` blocks and a FIFO free list in a declared
  order. Allocation takes the front block; a freed block joins the back.
* ``admit`` stores a prompt once in ceil(p / B) blocks and maps them into
  every sequence of a new group, so each prompt block counts one reference
  for each sequence (section 4.4, parallel sampling).
* ``append`` stores one token in the next slot of a sequence. A full last
  block takes a new block from the free list. A last block with a count
  above 1 is copied first: the writer gets the copy and the count of the
  original drops by 1 (copy-on-write, section 4.4).
* ``fork`` maps every block of a sequence into a new sequence of the same
  group and adds 1 to each count, as beam search needs (section 5.2).
* ``free`` drops one sequence. A block whose count reaches 0 returns to the
  free list in the same call, and no block returns at any other time.

Blocks are shared only inside a group, so a group can leave the GPU as a
whole. An operation that needs more free blocks than the free list holds
raises ``OutOfBlocksError`` and changes nothing. ``check`` recounts every
invariant from the tables, so tests can call it after each step.
"""

from __future__ import annotations

import re
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass

MAX_BLOCK_SIZE = 256
MAX_POOL_BLOCKS = 1 << 16
MAX_TOKEN_ID = (1 << 31) - 1
MAX_GROUP_SEQUENCES = 64
GPU = "gpu"
_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,30}[A-Za-z0-9])?")


class PagedKVError(ValueError):
    """Raised when a Day 86 input, operation or report breaks its contract."""


class OutOfBlocksError(PagedKVError):
    """Raised when a GPU operation needs more free blocks than the list holds."""


def require_int(value: object, name: str, low: int, high: int) -> int:
    """Return an int in [low, high]; a bool or another type is refused."""

    if type(value) is not int or not low <= value <= high:
        raise PagedKVError(f"{name} must be an integer in [{low}, {high}]")
    return value


def require_name(value: object, label: str) -> str:
    """Return a short ASCII name, so tables and reports stay readable."""

    if type(value) is not str or _NAME.fullmatch(value) is None:
        raise PagedKVError(f"{label} must be 1 to 32 letters, digits, '.', '_' or '-'")
    return value


def blocks_for(tokens: int, block_size: int) -> int:
    """Return ceil(tokens / block_size), the blocks that hold ``tokens`` slots."""

    return -(-tokens // block_size)


def _tokens(values: object, label: str) -> tuple[int, ...]:
    if type(values) is not tuple or not values:
        raise PagedKVError(f"{label} must be a nonempty tuple of token ids")
    for value in values:
        require_int(value, f"a {label} token id", 0, MAX_TOKEN_ID)
    return values


@dataclass(frozen=True)
class PoolConfig:
    """The block size, the pool size and the first free-list order.

    ``free_order`` lets an example hand out the physical block numbers of a
    figure in the paper; ``None`` means ascending block numbers.
    """

    block_size: int
    gpu_blocks: int
    free_order: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        require_int(self.block_size, "block_size", 1, MAX_BLOCK_SIZE)
        require_int(self.gpu_blocks, "gpu_blocks", 1, MAX_POOL_BLOCKS)
        order = self.free_order
        if order is not None and (
            type(order) is not tuple
            or any(type(block) is not int for block in order)
            or sorted(order) != list(range(self.gpu_blocks))
        ):
            raise PagedKVError("free_order must list every GPU block exactly once")

    def order(self) -> tuple[int, ...]:
        """Return the GPU free list before the first allocation."""

        if self.free_order is None:
            return tuple(range(self.gpu_blocks))
        return self.free_order

    def to_mapping(self) -> dict[str, object]:
        return {
            "block_size": self.block_size,
            "gpu_blocks": self.gpu_blocks,
            "free_order": list(self.order()),
        }


@dataclass(frozen=True)
class TableEntry:
    """One block table row: a logical block, its physical block, its filled slots."""

    logical: int
    physical: int
    filled: int

    def to_mapping(self) -> dict[str, int]:
        return {
            "logical": self.logical,
            "physical": self.physical,
            "filled": self.filled,
        }


@dataclass(frozen=True)
class BlockTable:
    """A sequence's block table, as section 4.2 describes it."""

    sequence: str
    group: str
    tokens: int
    entries: tuple[TableEntry, ...]

    def physical(self) -> tuple[int, ...]:
        return tuple(entry.physical for entry in self.entries)

    def to_mapping(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "group": self.group,
            "tokens": self.tokens,
            "entries": [entry.to_mapping() for entry in self.entries],
        }


@dataclass(frozen=True)
class AppendResult:
    """Where one appended token went, and the block it took or copied, if any."""

    sequence: str
    position: int
    physical: int
    allocated: int | None
    copied_from: int | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "position": self.position,
            "physical": self.physical,
            "allocated": self.allocated,
            "copied_from": self.copied_from,
        }


class _Pool:
    """Reference counts, slot contents and the FIFO free list of one device."""

    def __init__(self, device: str, size: int, order: Iterable[int]) -> None:
        self.device = device
        self.refcount = [0] * size
        self.slots: list[list[int]] = [[] for _ in range(size)]
        self.free: deque[int] = deque(order)

    @property
    def size(self) -> int:
        return len(self.refcount)

    @property
    def used(self) -> int:
        return self.size - len(self.free)

    def take(self) -> int:
        """Pop the front free block with a count of 1; refuse an empty list."""

        if not self.free:
            raise OutOfBlocksError(f"the {self.device} free list is empty")
        block = self.free.popleft()
        self.refcount[block] = 1
        return block

    def release(self, block: int) -> bool:
        """Drop one reference; free the block exactly when its count reaches 0."""

        if self.refcount[block] <= 0:
            raise PagedKVError(f"{self.device} block {block} has no reference to drop")
        self.refcount[block] -= 1
        if self.refcount[block]:
            return False
        self.slots[block] = []
        self.free.append(block)
        return True


class BlockManager:
    """A GPU block pool, block tables and the sequence groups that use them."""

    def __init__(self, config: PoolConfig) -> None:
        if type(config) is not PoolConfig:
            raise TypeError("config must be PoolConfig")
        self.config = config
        self.block_size = config.block_size
        self._gpu = _Pool(GPU, config.gpu_blocks, config.order())
        self._tables: dict[str, list[int]] = {}
        self._lengths: dict[str, int] = {}
        self._group_of: dict[str, str] = {}
        self._members: dict[str, list[str]] = {}

    # Queries.

    @property
    def free_gpu_blocks(self) -> int:
        return len(self._gpu.free)

    @property
    def used_gpu_blocks(self) -> int:
        return self._gpu.used

    def free_list(self) -> tuple[int, ...]:
        return tuple(self._gpu.free)

    def refcount(self, block: int) -> int:
        require_int(block, "block", 0, self._gpu.size - 1)
        return self._gpu.refcount[block]

    def block_slots(self, block: int) -> tuple[int, ...]:
        require_int(block, "block", 0, self._gpu.size - 1)
        return tuple(self._gpu.slots[block])

    def groups(self) -> tuple[str, ...]:
        return tuple(self._members)

    def sequences(self, group: str) -> tuple[str, ...]:
        return tuple(self._members[self._known_group(group)])

    def group_of(self, sequence: str) -> str:
        return self._group_of[self._known_sequence(sequence)]

    def length(self, sequence: str) -> int:
        return self._lengths[self._known_sequence(sequence)]

    def table(self, sequence: str) -> BlockTable:
        """Return the sequence's table with the filled slots of each block."""

        group = self._group_of[self._known_sequence(sequence)]
        return BlockTable(
            sequence=sequence,
            group=group,
            tokens=self._lengths[sequence],
            entries=tuple(
                TableEntry(index, block, len(self._gpu.slots[block]))
                for index, block in enumerate(self._tables[sequence])
            ),
        )

    def tokens(self, sequence: str) -> tuple[int, ...]:
        """Read a sequence back through its block table, slot by slot."""

        self._known_sequence(sequence)
        values: list[int] = []
        for block in self._tables[sequence]:
            values.extend(self._gpu.slots[block])
        return tuple(values)

    def append_need(self, group: str) -> int:
        """Return the free blocks that one append to every sequence of a group takes.

        A sequence with a full last block takes one block. The k sequences
        that share a partly filled last block take k - 1 copies, because the
        last writer finds a count of 1 and writes in place.
        """

        self._known_group(group)
        need = 0
        sharers: Counter[int] = Counter()
        for name in self._members[group]:
            if self._lengths[name] % self.block_size == 0:
                need += 1
            else:
                sharers[self._tables[name][-1]] += 1
        for block, count in sharers.items():
            if self._gpu.refcount[block] != count:
                raise PagedKVError(f"block {block} is shared outside its group")
            need += count - 1
        return need

    def sharing(self, group: str | None = None) -> tuple[int, int]:
        """Return (physical blocks used, blocks the same tables use unshared).

        Section 6.3 of the paper defines the memory saving of sharing as the
        blocks saved divided by the blocks without sharing.
        """

        if group is None:
            names = [name for members in self._members.values() for name in members]
        else:
            names = list(self._members[self._known_group(group)])
        shared: set[int] = set()
        unshared = 0
        for name in names:
            unshared += len(self._tables[name])
            shared.update(self._tables[name])
        return len(shared), unshared

    def state(self) -> dict[str, object]:
        """Return every field of the manager as plain data, for tests and reports."""

        return {
            "block_size": self.block_size,
            "pool": _pool_state(self._gpu),
            "groups": [
                {
                    "group": group,
                    "sequences": [self.table(name).to_mapping() for name in members],
                }
                for group, members in self._members.items()
            ],
        }

    # Operations.

    def admit(
        self, group: str, prompt: tuple[int, ...], sequences: tuple[str, ...]
    ) -> tuple[int, ...]:
        """Store a prompt once and map it into each new sequence; return its blocks."""

        require_name(group, "group")
        if group in self._members:
            raise PagedKVError(f"group {group} already exists")
        names = self._new_names(sequences)
        tokens = _tokens(prompt, "prompt")
        blocks = self._fill(tokens)
        for block in blocks:
            self._gpu.refcount[block] = len(names)
        self._members[group] = list(names)
        for name in names:
            self._tables[name] = list(blocks)
            self._lengths[name] = len(tokens)
            self._group_of[name] = group
        return blocks

    def append(self, sequence: str, token: int) -> AppendResult:
        """Store one token in the next slot, taking or copying a block if needed."""

        self._known_sequence(sequence)
        require_int(token, "token id", 0, MAX_TOKEN_ID)
        table = self._tables[sequence]
        position = self._lengths[sequence]
        allocated = copied = None
        if position % self.block_size == 0:
            block = self._gpu.take()
            table.append(block)
            allocated = block
        else:
            block = table[-1]
            if self._gpu.refcount[block] > 1:
                copy = self._gpu.take()
                self._gpu.slots[copy] = list(self._gpu.slots[block])
                self._gpu.refcount[block] -= 1
                table[-1] = copy
                allocated, copied, block = copy, block, copy
        self._gpu.slots[block].append(token)
        self._lengths[sequence] = position + 1
        return AppendResult(sequence, position, block, allocated, copied)

    def fork(self, parent: str, child: str) -> None:
        """Map every block of ``parent`` into a new sequence of the same group."""

        group = self._group_of[self._known_sequence(parent)]
        if len(self._members[group]) >= MAX_GROUP_SEQUENCES:
            raise PagedKVError(f"a group holds at most {MAX_GROUP_SEQUENCES} sequences")
        (name,) = self._new_names((child,))
        table = list(self._tables[parent])
        for block in table:
            self._gpu.refcount[block] += 1
        self._tables[name] = table
        self._lengths[name] = self._lengths[parent]
        self._group_of[name] = group
        self._members[group].append(name)

    def free(self, sequence: str) -> tuple[int, ...]:
        """Drop one sequence; return the blocks whose count reached 0, in table order."""

        self._known_sequence(sequence)
        freed = [block for block in self._tables[sequence] if self._gpu.release(block)]
        self._forget(sequence)
        return tuple(freed)

    def check(self) -> None:
        """Raise PagedKVError unless every pool, table and group invariant holds.

        Counts are recounted from the tables: a block in use is referenced by
        exactly as many table rows as its count says, all at one logical index
        of one group; a block is free exactly when its count is 0, and then it
        holds no token.
        """

        _check_pool(self._gpu)
        owners: dict[int, tuple[str, int]] = {}
        references: Counter[int] = Counter()
        for group, members in self._members.items():
            if not members:
                raise PagedKVError(f"group {group} has no sequence")
            for name in members:
                if self._group_of.get(name) != group:
                    raise PagedKVError(f"sequence {name} names another group")
                self._check_table(name, owners, references)
        for block in range(self._gpu.size):
            if references[block] != self._gpu.refcount[block]:
                raise PagedKVError(
                    f"block {block} has count {self._gpu.refcount[block]} "
                    f"but {references[block]} table references"
                )
        live = {name for members in self._members.values() for name in members}
        if set(self._group_of) != live or set(self._lengths) != live:
            raise PagedKVError("the sequence records do not match the groups")
        if set(self._tables) != live:
            raise PagedKVError("the block tables do not match the groups")

    # Helpers.

    def _known_group(self, group: object) -> str:
        if type(group) is not str or group not in self._members:
            raise PagedKVError(f"unknown group {group!r}")
        return group

    def _known_sequence(self, sequence: object) -> str:
        if type(sequence) is not str or sequence not in self._group_of:
            raise PagedKVError(f"unknown sequence {sequence!r}")
        return sequence

    def _new_names(self, sequences: object) -> tuple[str, ...]:
        if (
            type(sequences) is not tuple
            or not 1 <= len(sequences) <= MAX_GROUP_SEQUENCES
        ):
            raise PagedKVError(
                f"sequences must be a tuple of 1 to {MAX_GROUP_SEQUENCES} names"
            )
        for name in sequences:
            require_name(name, "sequence")
            if name in self._group_of:
                raise PagedKVError(f"sequence {name} already exists")
        if len(set(sequences)) != len(sequences):
            raise PagedKVError("sequence names must not repeat")
        return sequences

    def _fill(self, tokens: tuple[int, ...]) -> tuple[int, ...]:
        """Store tokens left to right in new blocks; take nothing if they do not fit."""

        need = blocks_for(len(tokens), self.block_size)
        if need > len(self._gpu.free):
            raise OutOfBlocksError(
                f"{need} blocks are needed and the GPU free list holds "
                f"{len(self._gpu.free)}"
            )
        blocks = []
        for index in range(need):
            block = self._gpu.take()
            start = index * self.block_size
            self._gpu.slots[block] = list(tokens[start : start + self.block_size])
            blocks.append(block)
        return tuple(blocks)

    def _forget(self, sequence: str) -> None:
        group = self._group_of.pop(sequence)
        del self._tables[sequence]
        del self._lengths[sequence]
        self._members[group].remove(sequence)
        if not self._members[group]:
            del self._members[group]

    def _check_table(
        self,
        name: str,
        owners: dict[int, tuple[str, int]],
        references: Counter[int],
    ) -> None:
        table = self._tables.get(name)
        length = self._lengths.get(name)
        if table is None or type(length) is not int or length < 1:
            raise PagedKVError(f"sequence {name} has no table or no tokens")
        if len(table) != blocks_for(length, self.block_size):
            raise PagedKVError(f"sequence {name} holds the wrong number of blocks")
        if len(set(table)) != len(table):
            raise PagedKVError(f"a block appears twice in the table of {name}")
        group = self._group_of[name]
        last = len(table) - 1
        for logical, block in enumerate(table):
            if not 0 <= block < self._gpu.size or self._gpu.refcount[block] == 0:
                raise PagedKVError(f"{name} maps to a free or unknown block {block}")
            if owners.setdefault(block, (group, logical)) != (group, logical):
                raise PagedKVError(
                    f"block {block} sits at two logical indexes or in two groups"
                )
            references[block] += 1
            filled = len(self._gpu.slots[block])
            expected = (
                self.block_size if logical < last else length - last * self.block_size
            )
            if filled != expected:
                raise PagedKVError(
                    f"logical block {logical} of {name} holds {filled} tokens, "
                    f"not {expected}"
                )


def _pool_state(pool: _Pool) -> dict[str, object]:
    return {
        "size": pool.size,
        "free": list(pool.free),
        "blocks": [
            {
                "block": block,
                "refcount": pool.refcount[block],
                "slots": pool.slots[block],
            }
            for block in range(pool.size)
            if pool.refcount[block]
        ],
    }


def _check_pool(pool: _Pool) -> None:
    free = list(pool.free)
    if len(set(free)) != len(free):
        raise PagedKVError(f"the {pool.device} free list repeats a block")
    members = set(free)
    if not members <= set(range(pool.size)):
        raise PagedKVError(f"the {pool.device} free list names an unknown block")
    for block in range(pool.size):
        count = pool.refcount[block]
        if count < 0:
            raise PagedKVError(f"{pool.device} block {block} has a negative count")
        if (block in members) != (count == 0):
            raise PagedKVError(
                f"{pool.device} block {block} must be free exactly when its count is 0"
            )
        if count == 0 and pool.slots[block]:
            raise PagedKVError(f"free {pool.device} block {block} still holds tokens")
