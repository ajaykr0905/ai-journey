"""Double binary tree all-reduce: two NCCL trees, each on one half of the buffer.

``nccl_double_tree`` ports ``ncclGetDtree`` from NCCL's ``src/graph/trees.cc``
(master at 351f33fd, read on 2026-11-27). The first tree is ``nccl_btree``.
The second tree has the same shape. For an even n it is the mirror: position
p goes to rank n - 1 - p. For an odd n it is a shift: position p goes to rank
(p + 1) mod n.

The NCCL 2.4 blog (read on 2026-11-27) states that no rank is a node in both
trees. ``tree_roles`` checks that statement for each n. It holds for every
even n: the mirror sends the even ranks, the nodes of the first tree, onto
the odd ranks. For an odd n, each tree of this shape has (n + 1) / 2 nodes, so
two trees need n + 1 node places among n ranks. NCCL's shift then makes rank
0 a node in both trees, the root of the first tree and a node of the second.

``double_tree_schedule`` splits the buffer into two chunks by ``partition``:
the first tree carries the first ceil(S / 2) elements and the second tree the
rest. Both trees run level by level in the same 2D steps, with no pipelining.
For S = 1, the second chunk is empty. Then the transfers of the second tree
move 0 bytes, and ``Schedule.counts().links`` still counts their links.
"""

from __future__ import annotations

from dataclasses import dataclass

from .collective_schedule import MAX_RANKS, Schedule, require_int, require_shape
from .collective_tree import RankTree, level_schedule, nccl_btree

ALGORITHM = "double_tree"


def nccl_double_tree(ranks: int) -> tuple[RankTree, RankTree]:
    """Return NCCL's two trees: the binary tree and its mirror or shift."""

    require_int(ranks, "ranks", 2, MAX_RANKS)
    first = nccl_btree(ranks)
    if ranks % 2:
        rank_at = tuple((position + 1) % ranks for position in range(ranks))
    else:
        rank_at = tuple(ranks - 1 - position for position in range(ranks))
    return first, first.relabel(rank_at)


@dataclass(frozen=True)
class TreeRoles:
    """Which ranks are nodes, that is ranks with a child, in one or both trees."""

    ranks: int
    first_nodes: tuple[int, ...]
    second_nodes: tuple[int, ...]
    nodes_in_both: tuple[int, ...]
    leaves_in_both: tuple[int, ...]

    @property
    def blog_statement_holds(self) -> bool:
        """The NCCL 2.4 blog: no rank is a node in both trees."""

        return not self.nodes_in_both

    def to_mapping(self) -> dict[str, object]:
        return {
            "ranks": self.ranks,
            "first_nodes": list(self.first_nodes),
            "second_nodes": list(self.second_nodes),
            "nodes_in_both": list(self.nodes_in_both),
            "leaves_in_both": list(self.leaves_in_both),
            "blog_statement_holds": self.blog_statement_holds,
        }


def tree_roles(ranks: int) -> TreeRoles:
    """Return the node sets of NCCL's two trees for ``ranks`` ranks."""

    first, second = nccl_double_tree(ranks)
    return TreeRoles(
        ranks=ranks,
        first_nodes=tuple(sorted(first.interior)),
        second_nodes=tuple(sorted(second.interior)),
        nodes_in_both=tuple(sorted(first.interior & second.interior)),
        leaves_in_both=tuple(sorted(first.leaves & second.leaves)),
    )


def double_tree_schedule(ranks: int, elements: int, element_bytes: int = 4) -> Schedule:
    """Build the 2D steps of the double tree all-reduce for one buffer."""

    require_shape(ranks, elements, element_bytes)
    return level_schedule(ALGORITHM, nccl_double_tree(ranks), elements, element_bytes)
