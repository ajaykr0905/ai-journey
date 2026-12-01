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
whole. Section 4.5 preempts all blocks of a group or none of them:

* ``swap_out`` copies each distinct block of a running group to a block of
  the CPU pool and frees the GPU block. A block that k sequences of the
  group share becomes one CPU block with count k, so the sharing survives.
  ``swap_in`` copies the blocks back to blocks from the GPU free list.
* ``evict`` frees every GPU block of a group of one sequence and keeps only
  its token ids. ``restore`` stores them again in new blocks, as one prompt
  step recomputes them. A group of several sequences must swap, because a
  recompute here would store each shared block once for each sequence.

An operation that needs more free blocks than a free list holds raises
``OutOfBlocksError`` for the GPU or ``SwapSpaceError`` for the CPU and
changes nothing. ``check`` recounts every invariant from the tables, so
tests can call it after each step.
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
CPU = "cpu"
WAITING = "waiting"
LOCATIONS = (GPU, CPU, WAITING)
_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,30}[A-Za-z0-9])?")


class PagedKVError(ValueError):
    """Raised when a Day 86 input, operation or report breaks its contract."""


class OutOfBlocksError(PagedKVError):
    """Raised when a GPU operation needs more free blocks than the list holds."""


class SwapSpaceError(PagedKVError):
    """Raised when a swap-out needs more CPU blocks than the CPU free list holds."""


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
    """The block size, the two pool sizes and the first GPU free-list order.

    ``free_order`` lets an example hand out the physical block numbers of a
    figure in the paper; ``None`` means ascending block numbers. The CPU pool
    holds swapped blocks and starts in ascending order.
    """

    block_size: int
    gpu_blocks: int
    free_order: tuple[int, ...] | None = None
    cpu_blocks: int = 0

    def __post_init__(self) -> None:
        require_int(self.block_size, "block_size", 1, MAX_BLOCK_SIZE)
        require_int(self.gpu_blocks, "gpu_blocks", 1, MAX_POOL_BLOCKS)
        require_int(self.cpu_blocks, "cpu_blocks", 0, MAX_POOL_BLOCKS)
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
            "cpu_blocks": self.cpu_blocks,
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
    """A sequence's block table, as section 4.2 describes it, and its location.

    The physical numbers name blocks of the GPU pool or of the CPU pool. A
    group that waits for a recompute has no table rows.
    """

    sequence: str
    group: str
    location: str
    tokens: int
    entries: tuple[TableEntry, ...]

    def physical(self) -> tuple[int, ...]:
        return tuple(entry.physical for entry in self.entries)

    def to_mapping(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "group": self.group,
            "location": self.location,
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
        self.error = OutOfBlocksError if device == GPU else SwapSpaceError
        self.refcount = [0] * size
        self.slots: list[list[int]] = [[] for _ in range(size)]
        self.free: deque[int] = deque(order)

    @property
    def size(self) -> int:
        return len(self.refcount)

    @property
    def used(self) -> int:
        return self.size - len(self.free)

    def require_free(self, need: int) -> None:
        if need > len(self.free):
            raise self.error(
                f"{need} {self.device} blocks are needed and the free list holds "
                f"{len(self.free)}"
            )

    def take(self) -> int:
        """Pop the front free block with a count of 1; refuse an empty list."""

        self.require_free(1)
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

    def move(self, block: int, target: _Pool) -> int:
        """Copy a block with its count to the target pool, then free it here."""

        moved = target.take()
        target.refcount[moved] = self.refcount[block]
        target.slots[moved] = self.slots[block]
        self.refcount[block] = 0
        self.slots[block] = []
        self.free.append(block)
        return moved


class BlockManager:
    """GPU and CPU block pools, block tables and the sequence groups that use them."""

    def __init__(self, config: PoolConfig) -> None:
        if type(config) is not PoolConfig:
            raise TypeError("config must be PoolConfig")
        self.config = config
        self.block_size = config.block_size
        self._gpu = _Pool(GPU, config.gpu_blocks, config.order())
        self._cpu = _Pool(CPU, config.cpu_blocks, range(config.cpu_blocks))
        self._tables: dict[str, list[int]] = {}
        self._lengths: dict[str, int] = {}
        self._kept: dict[str, tuple[int, ...]] = {}
        self._group_of: dict[str, str] = {}
        self._members: dict[str, list[str]] = {}
        self._where: dict[str, str] = {}

    # Queries.

    @property
    def free_gpu_blocks(self) -> int:
        return len(self._gpu.free)

    @property
    def used_gpu_blocks(self) -> int:
        return self._gpu.used

    @property
    def free_cpu_blocks(self) -> int:
        return len(self._cpu.free)

    @property
    def used_cpu_blocks(self) -> int:
        return self._cpu.used

    def free_list(self, device: str = GPU) -> tuple[int, ...]:
        return tuple(self._pool(device).free)

    def refcount(self, block: int, device: str = GPU) -> int:
        pool = self._pool(device)
        require_int(block, "block", 0, pool.size - 1)
        return pool.refcount[block]

    def block_slots(self, block: int, device: str = GPU) -> tuple[int, ...]:
        pool = self._pool(device)
        require_int(block, "block", 0, pool.size - 1)
        return tuple(pool.slots[block])

    def filled_slots(self, device: str = GPU) -> int:
        """Return the slots of a pool that hold a token; a shared slot counts once."""

        return sum(len(slots) for slots in self._pool(device).slots)

    def groups(self) -> tuple[str, ...]:
        return tuple(self._members)

    def sequences(self, group: str) -> tuple[str, ...]:
        return tuple(self._members[self._known_group(group)])

    def location(self, group: str) -> str:
        return self._where[self._known_group(group)]

    def group_of(self, sequence: str) -> str:
        return self._group_of[self._known_sequence(sequence)]

    def length(self, sequence: str) -> int:
        return self._lengths[self._known_sequence(sequence)]

    def table(self, sequence: str) -> BlockTable:
        """Return the sequence's table with the filled slots of each block."""

        group = self._group_of[self._known_sequence(sequence)]
        where = self._where[group]
        entries: tuple[TableEntry, ...] = ()
        if where != WAITING:
            pool = self._pool(where)
            entries = tuple(
                TableEntry(index, block, len(pool.slots[block]))
                for index, block in enumerate(self._tables[sequence])
            )
        return BlockTable(sequence, group, where, self._lengths[sequence], entries)

    def tokens(self, sequence: str) -> tuple[int, ...]:
        """Read a sequence back through its block table, slot by slot.

        A sequence that waits for a recompute returns the token ids it kept.
        """

        where = self._where[self._group_of[self._known_sequence(sequence)]]
        if where == WAITING:
            return self._kept[sequence]
        pool = self._pool(where)
        values: list[int] = []
        for block in self._tables[sequence]:
            values.extend(pool.slots[block])
        return tuple(values)

    def group_blocks(self, group: str) -> tuple[int, ...]:
        """Return each distinct block of a group once, in order of first use."""

        if self._where[self._known_group(group)] == WAITING:
            return ()
        ordered: dict[int, None] = {}
        for name in self._members[group]:
            ordered.update(dict.fromkeys(self._tables[name]))
        return tuple(ordered)

    def append_need(self, group: str) -> int:
        """Return the free blocks that one append to every sequence of a group takes.

        A sequence with a full last block takes one block. The k sequences
        that share a partly filled last block take k - 1 copies, because the
        last writer finds a count of 1 and writes in place.
        """

        self._require_where(group, GPU)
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

    def restore_need(self, group: str) -> int:
        """Return the GPU blocks that ``swap_in`` or ``restore`` takes for a group."""

        where = self._where[self._known_group(group)]
        if where == CPU:
            return len(self.group_blocks(group))
        if where == WAITING:
            (name,) = self._members[group]
            return blocks_for(len(self._kept[name]), self.block_size)
        raise PagedKVError(f"group {group} is already on the GPU")

    def sharing(self, group: str | None = None) -> tuple[int, int]:
        """Return (physical blocks used, blocks the same tables use unshared).

        Section 6.3 of the paper defines the memory saving of sharing as the
        blocks saved divided by the blocks without sharing. Only groups that
        hold blocks count.
        """

        if group is None:
            groups = list(self._members)
        else:
            groups = [self._known_group(group)]
        shared = unshared = 0
        for name in groups:
            if self._where[name] == WAITING:
                continue
            shared += len(self.group_blocks(name))
            unshared += sum(len(self._tables[item]) for item in self._members[name])
        return shared, unshared

    def state(self) -> dict[str, object]:
        """Return every field of the manager as plain data, for tests and reports."""

        return {
            "block_size": self.block_size,
            "pools": {
                pool.device: _pool_state(pool) for pool in (self._gpu, self._cpu)
            },
            "groups": [
                {
                    "group": group,
                    "location": self._where[group],
                    "sequences": [self.table(name).to_mapping() for name in members],
                    "kept": [list(self._kept.get(name, ())) for name in members],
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
        self._where[group] = GPU
        for name in names:
            self._tables[name] = list(blocks)
            self._lengths[name] = len(tokens)
            self._group_of[name] = group
        return blocks

    def append(self, sequence: str, token: int) -> AppendResult:
        """Store one token in the next slot, taking or copying a block if needed."""

        self._require_where(self._group_of[self._known_sequence(sequence)], GPU)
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
        self._require_where(group, GPU)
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
        """Drop one sequence; return the blocks whose count reached 0, in table order.

        A sequence on the CPU frees CPU blocks; a waiting one frees none.
        """

        where = self._where[self._group_of[self._known_sequence(sequence)]]
        freed: list[int] = []
        if where != WAITING:
            pool = self._pool(where)
            freed = [block for block in self._tables[sequence] if pool.release(block)]
        self._forget(sequence)
        return tuple(freed)

    def swap_out(self, group: str) -> tuple[tuple[int, int], ...]:
        """Move every block of a running group to the CPU; return (GPU, CPU) pairs.

        The GPU blocks join the back of the free list in order of first use.
        """

        blocks = self._movable(group, GPU)
        self._cpu.require_free(len(blocks))
        return self._move(group, blocks, self._gpu, self._cpu, CPU)

    def swap_in(self, group: str) -> tuple[tuple[int, int], ...]:
        """Move every block of a swapped group back; return (CPU, GPU) pairs."""

        blocks = self._movable(group, CPU)
        self._gpu.require_free(len(blocks))
        return self._move(group, blocks, self._cpu, self._gpu, GPU)

    def evict(self, group: str) -> tuple[int, ...]:
        """Free every GPU block of a group of one sequence; keep its token ids."""

        self._require_where(group, GPU)
        if len(self._members[group]) != 1:
            raise PagedKVError(
                "recompute applies to a group of one sequence; swap a group of several"
            )
        (name,) = self._members[group]
        kept = self.tokens(name)
        freed = tuple(
            block for block in self._tables.pop(name) if self._gpu.release(block)
        )
        self._kept[name] = kept
        self._where[group] = WAITING
        return freed

    def restore(self, group: str) -> tuple[int, ...]:
        """Store the kept tokens of a waiting group again, as one prompt step."""

        self._require_where(group, WAITING)
        (name,) = self._members[group]
        blocks = self._fill(self._kept[name])
        self._tables[name] = list(blocks)
        del self._kept[name]
        self._where[group] = GPU
        return blocks

    def check(self) -> None:
        """Raise PagedKVError unless every pool, table and group invariant holds.

        Counts are recounted from the tables: a block in use is referenced by
        exactly as many table rows as its count says, all at one logical index
        of one group; a block is free exactly when its count is 0, and then it
        holds no token. A waiting sequence keeps its tokens and no table.
        """

        for pool in (self._gpu, self._cpu):
            _check_pool(pool)
        owners: dict[tuple[str, int], tuple[str, int]] = {}
        references = {GPU: Counter(), CPU: Counter()}
        for group, members in self._members.items():
            where = self._where.get(group)
            if not members or where not in LOCATIONS:
                raise PagedKVError(f"group {group} has no sequence or no location")
            if where == WAITING and len(members) != 1:
                raise PagedKVError(f"waiting group {group} holds several sequences")
            for name in members:
                if self._group_of.get(name) != group:
                    raise PagedKVError(f"sequence {name} names another group")
                if where == WAITING:
                    kept = self._kept.get(name)
                    if type(kept) is not tuple or len(kept) != self._lengths.get(name):
                        raise PagedKVError(f"waiting sequence {name} lost its tokens")
                else:
                    self._check_table(name, where, owners, references[where])
        for pool in (self._gpu, self._cpu):
            counted = references[pool.device]
            for block in range(pool.size):
                if counted[block] != pool.refcount[block]:
                    raise PagedKVError(
                        f"{pool.device} block {block} has count "
                        f"{pool.refcount[block]} but {counted[block]} table references"
                    )
        live = {name for members in self._members.values() for name in members}
        if set(self._group_of) != live or set(self._lengths) != live:
            raise PagedKVError("the sequence records do not match the groups")
        waiting = {
            name for name in live if self._where[self._group_of[name]] == WAITING
        }
        if set(self._tables) != live - waiting or set(self._kept) != waiting:
            raise PagedKVError("the block tables do not match the groups")
        if set(self._where) != set(self._members):
            raise PagedKVError("the group locations do not match the groups")

    # Helpers.

    def _pool(self, device: str) -> _Pool:
        if device == GPU:
            return self._gpu
        if device == CPU:
            return self._cpu
        raise PagedKVError(f"device must be {GPU!r} or {CPU!r}")

    def _known_group(self, group: object) -> str:
        if type(group) is not str or group not in self._members:
            raise PagedKVError(f"unknown group {group!r}")
        return group

    def _known_sequence(self, sequence: object) -> str:
        if type(sequence) is not str or sequence not in self._group_of:
            raise PagedKVError(f"unknown sequence {sequence!r}")
        return sequence

    def _require_where(self, group: str, where: str) -> None:
        if self._where[self._known_group(group)] != where:
            raise PagedKVError(f"group {group} is not on {where}")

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

        self._gpu.require_free(blocks_for(len(tokens), self.block_size))
        blocks = []
        for start in range(0, len(tokens), self.block_size):
            block = self._gpu.take()
            self._gpu.slots[block] = list(tokens[start : start + self.block_size])
            blocks.append(block)
        return tuple(blocks)

    def _movable(self, group: str, where: str) -> tuple[int, ...]:
        self._require_where(group, where)
        blocks = self.group_blocks(group)
        pool = self._pool(where)
        counted = Counter(
            block for name in self._members[group] for block in self._tables[name]
        )
        for block in blocks:
            if pool.refcount[block] != counted[block]:
                raise PagedKVError(f"{where} block {block} is shared outside its group")
        return blocks

    def _move(
        self,
        group: str,
        blocks: tuple[int, ...],
        source: _Pool,
        target: _Pool,
        where: str,
    ) -> tuple[tuple[int, int], ...]:
        mapping = {block: source.move(block, target) for block in blocks}
        for name in self._members[group]:
            self._tables[name] = [mapping[block] for block in self._tables[name]]
        self._where[group] = where
        return tuple(mapping.items())

    def _forget(self, sequence: str) -> None:
        group = self._group_of.pop(sequence)
        self._tables.pop(sequence, None)
        self._kept.pop(sequence, None)
        del self._lengths[sequence]
        self._members[group].remove(sequence)
        if not self._members[group]:
            del self._members[group]
            del self._where[group]

    def _check_table(
        self,
        name: str,
        where: str,
        owners: dict[tuple[str, int], tuple[str, int]],
        references: Counter[int],
    ) -> None:
        pool = self._pool(where)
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
            if not 0 <= block < pool.size or pool.refcount[block] == 0:
                raise PagedKVError(f"{name} maps to a free or unknown block {block}")
            if owners.setdefault((where, block), (group, logical)) != (group, logical):
                raise PagedKVError(
                    f"{where} block {block} sits at two logical indexes or in two "
                    "groups"
                )
            references[block] += 1
            filled = len(pool.slots[block])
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
                "slots": list(pool.slots[block]),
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
