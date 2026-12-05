"""Worked examples that replay figures 6 to 9 of the paper and two preemptions.

Each example is a declared list of operations on words. A word's token id is
its index in the example's vocabulary, the words in order of first use, so
every block reads back as the words that the figure draws.

* Figure 6: one prompt of 7 tokens with block size 4, then two decode steps.
* Figure 7: two requests in one pool, with blocks that interleave.
* Figure 8: parallel sampling of two outputs that share the prompt, then
  copy-on-write of the shared last block.
* Figure 9: beam search with width 4, then two candidates freed and four new
  candidates forked from the other two.
* Two preemptions of section 4.5: a swap of a group of two samples to the CPU
  and back, and a recompute of a group of one sequence.

Figures 6 to 8 need the free list to hand out the block numbers that each
figure draws, so their pools declare that order. Figure 9 gets the numbers of
the paper from the ascending order of a FIFO free list.
"""

from __future__ import annotations

from dataclasses import dataclass

from .paged_kv_blocks import (
    CPU,
    AppendResult,
    BlockManager,
    PagedKVError,
    PoolConfig,
    require_name,
)

ADMIT = "admit"
APPEND = "append"
FORK = "fork"
FREE = "free"
SWAP_OUT = "swap_out"
SWAP_IN = "swap_in"
EVICT = "evict"
RESTORE = "restore"
GROUP_KINDS = (SWAP_OUT, SWAP_IN, EVICT, RESTORE)
KINDS = (ADMIT, APPEND, FORK, FREE, *GROUP_KINDS)


@dataclass(frozen=True)
class Operation:
    """One step of an example: the kind, its target and its words or names."""

    kind: str
    target: str
    words: tuple[str, ...] = ()
    names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise PagedKVError(f"operation kind must be one of {KINDS}")
        require_name(self.target, "operation target")
        if type(self.words) is not tuple or type(self.names) is not tuple:
            raise PagedKVError("words and names must be tuples")
        expected = {
            ADMIT: (True, True),
            APPEND: (True, False),
            FORK: (False, True),
        }.get(self.kind, (False, False))
        if (bool(self.words), bool(self.names)) != expected:
            raise PagedKVError(f"a {self.kind} operation has the wrong fields")
        if self.kind == APPEND and len(self.words) != 1:
            raise PagedKVError("an append stores exactly one word")
        if self.kind == FORK and len(self.names) != 1:
            raise PagedKVError("a fork creates exactly one sequence")
        for word in self.words:
            if type(word) is not str or not word.isascii() or not word.isprintable():
                raise PagedKVError("words must be printable ASCII text")

    def to_mapping(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "target": self.target,
            "words": list(self.words),
            "names": list(self.names),
        }


@dataclass(frozen=True)
class Example:
    """A pool and the operations of one figure."""

    name: str
    figure: str
    pool: PoolConfig
    operations: tuple[Operation, ...]

    def vocabulary(self) -> tuple[str, ...]:
        """Return each word once, in order of first use."""

        words = [word for operation in self.operations for word in operation.words]
        return tuple(dict.fromkeys(words))


def admit(group: str, prompt: str, *sequences: str) -> Operation:
    return Operation(ADMIT, group, tuple(prompt.split()), sequences)


def append(sequence: str, word: str) -> Operation:
    return Operation(APPEND, sequence, (word,))


def fork(parent: str, child: str) -> Operation:
    return Operation(FORK, parent, (), (child,))


def free(sequence: str) -> Operation:
    return Operation(FREE, sequence)


def group_step(kind: str, group: str) -> Operation:
    return Operation(kind, group)


PROMPT = "Four score and seven years ago our"
FIGURE_6 = Example(
    "figure-6",
    "Figure 6: block table translation",
    PoolConfig(block_size=4, gpu_blocks=9, free_order=(7, 1, 3, 0, 2, 4, 5, 6, 8)),
    (admit("A", PROMPT, "A"), append("A", "fathers"), append("A", "brought")),
)
FIGURE_7 = Example(
    "figure-7",
    "Figure 7: two requests in one pool",
    PoolConfig(block_size=4, gpu_blocks=9, free_order=(7, 1, 5, 2, 3, 0, 4, 6, 8)),
    (
        admit("A", PROMPT, "A"),
        admit("B", "It was the best of times", "B"),
        append("A", "fathers"),
        append("A", "brought"),
    ),
)
FIGURE_8 = Example(
    "figure-8",
    "Figure 8: parallel sampling with copy-on-write",
    PoolConfig(block_size=4, gpu_blocks=9, free_order=(7, 1, 3, 0, 2, 4, 5, 6, 8)),
    (admit("A", PROMPT, "A1", "A2"), append("A1", "fathers"), append("A2", "mothers")),
)


def _beam_operations() -> tuple[Operation, ...]:
    """Build the beam of figure 9: 4 candidates of 4 full blocks, then a new beam.

    The prompt fills block 0. Candidate 3 forks first and gets its own blocks
    from the second block on. Candidates 1 and 2 fork from candidate 0 after
    three blocks, so candidates 0 to 2 diverge at the fourth block. Then the
    new top 4 all come from candidates 1 and 2, so candidates 0 and 3 are
    freed, and each new candidate writes a fifth block.
    """

    steps = [admit("beam", "p1 p2 p3 p4", "c0"), fork("c0", "c3")]
    for position in range(5, 13):
        steps += [append("c0", f"c0:{position}"), append("c3", f"c3:{position}")]
    steps += [fork("c0", "c1"), fork("c0", "c2")]
    for position in range(13, 17):
        steps += [
            append(name, f"{name}:{position}") for name in ("c0", "c1", "c2", "c3")
        ]
    steps += [free("c0"), free("c3"), fork("c1", "c1b"), fork("c2", "c2b")]
    steps += [append(name, f"{name}:17") for name in ("c1", "c1b", "c2", "c2b")]
    return tuple(steps)


FIGURE_9 = Example(
    "figure-9",
    "Figure 9: beam search with width 4",
    PoolConfig(block_size=4, gpu_blocks=13),
    _beam_operations(),
)

# Request A grows until the free list is empty. Then B, the later request,
# leaves the GPU as a whole and comes back after A finishes.
_GROWTH = (append("A", "a4"), append("A", "a5"), append("A", "a6"))
PREEMPT_SWAP = Example(
    "preempt-swap",
    "Section 4.5: swap a group of two samples out and back in",
    PoolConfig(block_size=2, gpu_blocks=6, cpu_blocks=6),
    (
        admit("A", "a1 a2 a3", "A"),
        admit("B", "b1 b2 b3", "B1", "B2"),
        append("B1", "x1"),
        append("B2", "y1"),
        *_GROWTH,
        group_step(SWAP_OUT, "B"),
        append("A", "a7"),
        free("A"),
        group_step(SWAP_IN, "B"),
        append("B1", "x2"),
        append("B2", "y2"),
    ),
)
PREEMPT_RECOMPUTE = Example(
    "preempt-recompute",
    "Section 4.5: recompute a group of one sequence",
    PoolConfig(block_size=2, gpu_blocks=6),
    (
        admit("A", "a1 a2 a3", "A"),
        admit("B", "b1 b2 b3", "B"),
        append("B", "b4"),
        append("B", "b5"),
        *_GROWTH,
        group_step(EVICT, "B"),
        append("A", "a7"),
        free("A"),
        group_step(RESTORE, "B"),
        append("B", "b6"),
    ),
)
EXAMPLES = (FIGURE_6, FIGURE_7, FIGURE_8, FIGURE_9, PREEMPT_SWAP, PREEMPT_RECOMPUTE)


def example(name: str) -> Example:
    for item in EXAMPLES:
        if item.name == name:
            return item
    raise PagedKVError(f"unknown example {name!r}")


def _result(value: object) -> object:
    if isinstance(value, AppendResult):
        return value.to_mapping()
    return [list(item) if isinstance(item, tuple) else item for item in value]


def words_of(
    manager: BlockManager, sequence: str, vocabulary: tuple[str, ...]
) -> list[str]:
    """Read a sequence through its table and name each token by its word."""

    return [vocabulary[token] for token in manager.tokens(sequence)]


def run_example(item: Example) -> tuple[BlockManager, list[dict[str, object]]]:
    """Apply each operation, check every invariant, and record the state after it."""

    if type(item) is not Example:
        raise TypeError("item must be Example")
    vocabulary = item.vocabulary()
    index = {word: number for number, word in enumerate(vocabulary)}
    manager = BlockManager(item.pool)
    steps = []
    for number, operation in enumerate(item.operations):
        if operation.kind == ADMIT:
            ids = tuple(index[word] for word in operation.words)
            result = manager.admit(operation.target, ids, operation.names)
        elif operation.kind == APPEND:
            result = manager.append(operation.target, index[operation.words[0]])
        elif operation.kind == FORK:
            manager.fork(operation.target, operation.names[0])
            result = ()
        elif operation.kind == FREE:
            result = manager.free(operation.target)
        else:
            result = getattr(manager, operation.kind)(operation.target)
        manager.check()
        steps.append(
            {
                "step": number,
                "operation": operation.to_mapping(),
                "result": _result(result),
                "free_list": list(manager.free_list()),
                "cpu_free_list": list(manager.free_list(CPU)),
                "tables": [
                    manager.table(name).to_mapping()
                    for group in manager.groups()
                    for name in manager.sequences(group)
                ],
            }
        )
    return manager, steps
