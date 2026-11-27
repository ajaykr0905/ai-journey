"""Binary tree all-reduce on NCCL's tree shape: reduce to the root, then broadcast.

``nccl_btree`` ports ``ncclGetBtree`` from NCCL's ``src/graph/trees.cc``
(master at 351f33fd, read on 2026-11-27). Rank 0 is the root and has one
child, the largest power of two below n. A rank r > 0 whose lowest set bit
is b has the parent (r ^ b) | 2b, or r ^ b when (r ^ b) | 2b is not a rank.
Its children are r - b/2 and the largest of r + b/2, r + b/4, ..., r + 1 that
is a rank, so an odd rank is a leaf and an even rank has one or two children.

``tree_schedule`` runs the whole buffer through that tree level by level, as
a reduce and then a broadcast, with no pipelining:

* reduce step t, for t = 1 to D, where D is the tree depth: every rank at
  depth D - t + 1 sends its partial sum to its parent, which adds it. A parent
  with two children receives two messages in one step.
* broadcast step t: every rank at depth t - 1 copies the sum to each child.

Thus the tree takes 2D steps, and D is ceil(log2 n). ``level_schedule``
also runs several trees at once, each on its own chunk, for the double tree.
"""

from __future__ import annotations

from dataclasses import dataclass

from .collective_schedule import (
    MAX_RANKS,
    CollectiveError,
    Schedule,
    Step,
    Transfer,
    partition,
    require_int,
    require_shape,
)

ALGORITHM = "tree"
PHASES = ("reduce", "broadcast")
NCCL_TREES_SOURCE = (
    "https://raw.githubusercontent.com/NVIDIA/nccl/"
    "351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/trees.cc"
)


def ceil_log2(value: int) -> int:
    """Return the smallest L with 2**L >= value, for value >= 1."""

    require_int(value, "value", 1, 1 << 62)
    return (value - 1).bit_length()


def _depths(parents: tuple[int, ...]) -> tuple[int, ...]:
    """Walk each rank up to the root; a walk of n steps or more means a cycle."""

    depths = []
    for rank in range(len(parents)):
        depth, current = 0, rank
        while parents[current] != -1:
            current = parents[current]
            depth += 1
            if depth >= len(parents):
                raise CollectiveError("the parents form a cycle")
        depths.append(depth)
    return tuple(depths)


@dataclass(frozen=True)
class RankTree:
    """One rooted tree over ranks 0 to n - 1, with at most two children per rank."""

    parents: tuple[int, ...]
    children: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        ranks = len(self.parents)
        require_int(ranks, "tree ranks", 2, MAX_RANKS)
        if type(self.parents) is not tuple or type(self.children) is not tuple:
            raise CollectiveError("parents and children must be tuples")
        if len(self.children) != ranks:
            raise CollectiveError("a tree needs one child list per rank")
        roots = [rank for rank, parent in enumerate(self.parents) if parent == -1]
        if len(roots) != 1:
            raise CollectiveError("a tree must have exactly one root")
        for rank, parent in enumerate(self.parents):
            if parent != -1:
                require_int(parent, "parent", 0, ranks - 1)
                if rank not in self.children[parent]:
                    raise CollectiveError(f"rank {rank} is not a child of its parent")
        for rank, children in enumerate(self.children):
            if type(children) is not tuple or len(children) > 2:
                raise CollectiveError("a rank has at most two children, as a tuple")
            for child in children:
                require_int(child, "child", 0, ranks - 1)
                if self.parents[child] != rank:
                    raise CollectiveError(f"rank {child} does not name its parent")
            if len(set(children)) != len(children):
                raise CollectiveError(f"rank {rank} lists a child twice")
        _depths(self.parents)

    @property
    def ranks(self) -> int:
        return len(self.parents)

    @property
    def root(self) -> int:
        return self.parents.index(-1)

    @property
    def depths(self) -> tuple[int, ...]:
        """Return the distance of each rank from the root."""

        return _depths(self.parents)

    @property
    def depth(self) -> int:
        return max(self.depths)

    @property
    def interior(self) -> frozenset[int]:
        """Return the ranks that have a child: the nodes of the NCCL blog."""

        return frozenset(rank for rank in range(self.ranks) if self.children[rank])

    @property
    def leaves(self) -> frozenset[int]:
        return frozenset(range(self.ranks)) - self.interior

    @property
    def level_fanout(self) -> tuple[int, ...]:
        """Return, for each depth 0 to D - 1, the most children of one rank there."""

        depths = self.depths
        return tuple(
            max(
                len(self.children[rank])
                for rank in range(self.ranks)
                if depths[rank] == level
            )
            for level in range(self.depth)
        )

    def relabel(self, rank_at: tuple[int, ...]) -> RankTree:
        """Return the same shape with position p held by rank ``rank_at[p]``."""

        if sorted(rank_at) != list(range(self.ranks)):
            raise CollectiveError("a relabel must be a permutation of the ranks")
        parents = [0] * self.ranks
        children: list[tuple[int, ...]] = [()] * self.ranks
        for position in range(self.ranks):
            parent = self.parents[position]
            parents[rank_at[position]] = -1 if parent == -1 else rank_at[parent]
            children[rank_at[position]] = tuple(
                rank_at[child] for child in self.children[position]
            )
        return RankTree(tuple(parents), tuple(children))

    def to_mapping(self) -> dict[str, object]:
        return {
            "parents": list(self.parents),
            "children": [list(children) for children in self.children],
            "depth": self.depth,
            "interior": sorted(self.interior),
            "level_fanout": list(self.level_fanout),
        }


def _btree_links(ranks: int, rank: int) -> tuple[int, tuple[int, ...]]:
    """Return the parent and children of one rank, as ncclGetBtree computes them."""

    bit = 1
    while bit < ranks and not bit & rank:
        bit <<= 1
    if rank == 0:
        return -1, (bit >> 1,)
    up = (rank ^ bit) | (bit << 1)
    if up >= ranks:
        up = rank ^ bit
    low = bit >> 1
    if low == 0:
        return up, ()
    down1 = rank + low
    while down1 >= ranks:
        down1 = rank + low if low else -1
        low >>= 1
    return up, (rank - (bit >> 1),) if down1 == -1 else (rank - (bit >> 1), down1)


def nccl_btree(ranks: int) -> RankTree:
    """Build NCCL's binary tree over ``ranks`` ranks, rooted at rank 0."""

    require_int(ranks, "ranks", 2, MAX_RANKS)
    links = [_btree_links(ranks, rank) for rank in range(ranks)]
    return RankTree(
        tuple(parent for parent, _ in links),
        tuple(children for _, children in links),
    )


def level_schedule(
    algorithm: str,
    trees: tuple[RankTree, ...],
    elements: int,
    element_bytes: int,
) -> Schedule:
    """Reduce and then broadcast chunk k of the buffer on tree k, level by level."""

    if type(trees) is not tuple or not trees:
        raise CollectiveError("a level schedule needs at least one tree")
    for tree in trees:
        if type(tree) is not RankTree:
            raise TypeError("each tree must be RankTree")
    ranks = trees[0].ranks
    require_shape(ranks, elements, element_bytes)
    if any(tree.ranks != ranks for tree in trees):
        raise CollectiveError("all trees must span the same ranks")
    chunks = partition(elements, len(trees))
    shapes = [(tree, tree.depths, chunk) for tree, chunk in zip(trees, chunks)]
    height = max(tree.depth for tree in trees)
    steps = []
    for step in range(1, height + 1):
        transfers = []
        for tree, depths, chunk in shapes:
            level = tree.depth - step + 1
            for rank in range(ranks):
                if level >= 1 and depths[rank] == level:
                    transfers.append(
                        Transfer(
                            rank,
                            tree.parents[rank],
                            chunk.index,
                            chunk.start,
                            chunk.stop,
                            "reduce",
                        )
                    )
        steps.append(Step(PHASES[0], tuple(transfers)))
    for step in range(1, height + 1):
        transfers = []
        for tree, depths, chunk in shapes:
            for rank in range(ranks):
                if step <= tree.depth and depths[rank] == step - 1:
                    for child in tree.children[rank]:
                        transfers.append(
                            Transfer(
                                rank,
                                child,
                                chunk.index,
                                chunk.start,
                                chunk.stop,
                                "copy",
                            )
                        )
        steps.append(Step(PHASES[1], tuple(transfers)))
    return Schedule(
        algorithm=algorithm,
        ranks=ranks,
        elements=elements,
        element_bytes=element_bytes,
        chunks=chunks,
        steps=tuple(steps),
    )


def tree_schedule(ranks: int, elements: int, element_bytes: int = 4) -> Schedule:
    """Build the 2D steps of the binary tree all-reduce for one buffer."""

    require_shape(ranks, elements, element_bytes)
    return level_schedule(ALGORITHM, (nccl_btree(ranks),), elements, element_bytes)
