"""A radix tree keyed by token ids that holds the KV of computed prefixes.

RadixAttention, as the SGLang paper names it, keeps the KV cache of
earlier requests in a radix tree, so that a new request can reuse the
longest cached prefix of its prompt and compute only the rest. Each edge of
this tree holds a run of token ids and one payload, the KV of those tokens.
The payload type is open: the engine stores tensors, and the tests and the
schedule plan store plain lengths or tuples. A ``Payloads`` object tells the
tree how to split, cut and size a payload.

The rules are exact, so the verifier can replay them with its own code:

- each ``match`` and each ``insert`` takes the next stamp of one counter,
  and every token on its path takes that stamp. A match or an insert that
  ends inside an edge splits the edge, so the tokens of one edge always
  share one stamp;
- ``longest_prefix`` only reads: it sets no stamp and splits no edge;
- after each insert, while the tree holds more tokens than its capacity, it
  cuts tokens from the end of the leaf with the oldest stamp. Two leaves
  never share a stamp, because one path holds at most one leaf. So this is
  the least recently used leaf, and the tree removes exactly the excess.

A cut or a split makes new payloads, so no payload holds the memory of
evicted tokens, and ``clear`` frees every payload at once. Nothing here
imports torch.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from .radix_serve_config import MAX_CAPACITY_TOKENS, RadixServeError

TREE_RULE = (
    "radix tree keyed by token ids; each match and insert takes the next stamp "
    "and stamps every token of its path, splitting an edge where the path ends "
    "inside it; longest_prefix reads only; after each insert, while the tree "
    "holds more than capacity_tokens, it cuts tokens from the end of the leaf "
    "with the oldest stamp"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RadixServeError(message)


class Payloads(Protocol):
    """How the tree splits, cuts and sizes the payload of one edge."""

    def split(self, payload: object, at: int) -> tuple[object, object]: ...

    def head(self, payload: object, keep: int) -> object: ...

    def nbytes(self, payload: object) -> int: ...


class LengthPayloads:
    """Payloads that are only token counts: the schedule plan needs no KV."""

    def split(self, payload: object, at: int) -> tuple[object, object]:
        return at, payload - at

    def head(self, payload: object, keep: int) -> object:
        return keep

    def nbytes(self, payload: object) -> int:
        return 0


class TuplePayloads:
    """Payloads that are tuples, one item for each token: tests read them back."""

    def split(self, payload: object, at: int) -> tuple[object, object]:
        return payload[:at], payload[at:]

    def head(self, payload: object, keep: int) -> object:
        return payload[:keep]

    def nbytes(self, payload: object) -> int:
        return len(payload)


class _Node:
    __slots__ = ("tokens", "payload", "children", "parent", "stamp", "live")

    def __init__(
        self,
        tokens: tuple[int, ...],
        payload: object,
        parent: _Node | None,
        stamp: int,
    ) -> None:
        self.tokens = tokens
        self.payload = payload
        self.children: dict[int, _Node] = {}
        self.parent = parent
        self.stamp = stamp
        self.live = True


def _common(edge: tuple[int, ...], tokens: Sequence[int], start: int) -> int:
    """How many tokens of ``edge`` equal ``tokens`` from ``start`` on."""

    stop = min(len(edge), len(tokens) - start)
    if tuple(tokens[start : start + stop]) == edge[:stop]:
        return stop
    count = 0
    while count < stop and edge[count] == tokens[start + count]:
        count += 1
    return count


@dataclass(frozen=True)
class Match:
    """The tokens that a match found and the payload of each edge on its path.

    Each segment is ``(start, payload)``: the payload holds the tokens from
    ``start`` to the start of the next segment, or to ``length``.
    """

    length: int
    segments: tuple[tuple[int, object], ...]


class RadixTree:
    """Prefix KV of earlier requests, keyed by token ids, with LRU leaf cuts."""

    def __init__(self, capacity_tokens: int, payloads: Payloads) -> None:
        _require(
            type(capacity_tokens) is int
            and 1 <= capacity_tokens <= MAX_CAPACITY_TOKENS,
            f"capacity_tokens must be an integer in [1, {MAX_CAPACITY_TOKENS}]",
        )
        self.capacity_tokens = capacity_tokens
        self.payloads = payloads
        self.root = _Node((), None, None, 0)
        self.cached_tokens = 0
        self.inserted_tokens = 0
        self.evicted_tokens = 0
        self._clock = 0
        self._serial = 0
        self._leaves: list[tuple[int, int, _Node]] = []

    def _stamp(self) -> int:
        self._clock += 1
        return self._clock

    def _push_leaf(self, node: _Node) -> None:
        if node is not self.root and not node.children:
            self._serial += 1
            heapq.heappush(self._leaves, (node.stamp, self._serial, node))

    def _split(self, node: _Node, at: int) -> _Node:
        """Cut ``node`` after ``at`` tokens; return the new upper part."""

        first, rest = self.payloads.split(node.payload, at)
        parent = node.parent
        upper = _Node(node.tokens[:at], first, parent, node.stamp)
        node.tokens = node.tokens[at:]
        node.payload = rest
        node.parent = upper
        upper.children[node.tokens[0]] = node
        parent.children[upper.tokens[0]] = upper
        return upper

    def longest_prefix(self, tokens: Sequence[int]) -> int:
        """How many leading tokens the tree holds; changes nothing."""

        node, position = self.root, 0
        while position < len(tokens):
            child = node.children.get(tokens[position])
            if child is None:
                break
            common = _common(child.tokens, tokens, position)
            position += common
            if common < len(child.tokens):
                break
            node = child
        return position

    def _walk(self, tokens: Sequence[int], stamp: int) -> tuple[_Node, int, list]:
        """Stamp the cached path of ``tokens``; split where it ends in an edge."""

        node, position, segments = self.root, 0, []
        while position < len(tokens):
            child = node.children.get(tokens[position])
            if child is None:
                break
            common = _common(child.tokens, tokens, position)
            inside = common < len(child.tokens)
            if inside:
                child = self._split(child, common)
            child.stamp = stamp
            segments.append((position, child.payload))
            position += common
            node = child
            if inside:
                break
        return node, position, segments

    def match(self, tokens: Sequence[int]) -> Match:
        """Return the longest cached prefix of ``tokens`` and stamp its path."""

        node, position, segments = self._walk(tokens, self._stamp())
        self._push_leaf(node)
        return Match(position, tuple(segments))

    def insert(
        self, tokens: Sequence[int], source: Callable[[int, int], object]
    ) -> int:
        """Add ``tokens``; ``source(start, stop)`` gives the KV that the tree lacks.

        Return the count of tokens added, then cut the oldest leaves to fit.
        """

        _require(len(tokens) > 0, "an insert needs at least one token")
        stamp = self._stamp()
        node, position, _ = self._walk(tokens, stamp)
        added = len(tokens) - position
        if added:
            payload = source(position, len(tokens))
            leaf = _Node(tuple(tokens[position:]), payload, node, stamp)
            node.children[leaf.tokens[0]] = leaf
            node = leaf
            self.cached_tokens += added
            self.inserted_tokens += added
        self._push_leaf(node)
        self._evict()
        return added

    def _evict(self) -> None:
        while self.cached_tokens > self.capacity_tokens:
            stamp, _, node = heapq.heappop(self._leaves)
            if not node.live or node.children or node.stamp != stamp:
                continue
            excess = self.cached_tokens - self.capacity_tokens
            if excess >= len(node.tokens):
                del node.parent.children[node.tokens[0]]
                node.live = False
                self.cached_tokens -= len(node.tokens)
                self.evicted_tokens += len(node.tokens)
                self._push_leaf(node.parent)
            else:
                keep = len(node.tokens) - excess
                node.tokens = node.tokens[:keep]
                node.payload = self.payloads.head(node.payload, keep)
                self.cached_tokens -= excess
                self.evicted_tokens += excess
                self._push_leaf(node)

    def clear(self) -> None:
        """Drop every edge, so that no parent link keeps a payload alive.

        Each edge points to its parent and its children, a cycle that only
        the cyclic garbage collector could free. A pass clears its tree when
        it ends, so its KV tensors free at once.
        """

        for node in self.nodes():
            node.children = {}
            node.parent = None
            node.payload = None
            node.live = False
        self.root.children = {}
        self._leaves = []
        self.cached_tokens = 0

    def nodes(self) -> list[_Node]:
        """Every edge of the tree below the root, parents before children."""

        found, stack = [], list(self.root.children.values())
        while stack:
            node = stack.pop()
            found.append(node)
            stack.extend(node.children.values())
        return found

    def storage_bytes(self) -> int:
        """The bytes of every payload that the tree holds."""

        return sum(self.payloads.nbytes(node.payload) for node in self.nodes())

    def check(self) -> None:
        """Raise unless the counts, the child keys and the stamps agree."""

        total = 0
        for node in self.nodes():
            _require(bool(node.tokens) and node.live, "an edge is empty or dead")
            _require(
                node.parent.children.get(node.tokens[0]) is node,
                "a child is not under its first token",
            )
            _require(
                node.parent is self.root or node.parent.stamp >= node.stamp,
                "a child is newer than its parent",
            )
            total += len(node.tokens)
        _require(total == self.cached_tokens, "the token count drifted")
        _require(total <= self.capacity_tokens, "the tree holds more than capacity")
