"""An exact radix tree prefix cache, as the SGLang paper describes RadixAttention.

Section 3 of Zheng et al., "SGLang: Efficient Execution of Structured
Language Model Programs" (arXiv:2312.07104v2), names the parts that this
module keeps:

* a radix tree maps token sequences to their KV cache. An edge holds a run
  of tokens of any length, and the KV of each token sits in a page of one
  token;
* the tree keeps the KV of prompts and of outputs after a request finishes;
* each node counts the running requests that use it, and only a node at
  count zero can be evicted;
* an LRU policy evicts the least recently used leaf first, so a common
  ancestor stays until it becomes a leaf too;
* the cached tokens and the running requests share one pool of tokens.

A match or an insert that ends inside an edge splits its node in two, as
node "b" splits at step 4 of the paper's Figure 3. Then a request can hold
exactly the tokens that it matched. A split moves no KV.

Each match and each insert takes the next tick of a logical clock and
stamps every node on its path. Thus the nodes that share a stamp lie on one
root path, at most one of them is a leaf, and the LRU leaf is unique
without a tie rule. A read-only ``peek`` stamps nothing.

A request must compute its last prompt token to get logits, so a hit covers
at most prompt tokens - 1. The paper states no cap: the lab takes the cap
of the Day 87 lab, without its rounding to whole blocks. Each slot holds the
Day 87 KV stand-in, so a wrong hit shows as content that differs from a run
with no cache.

``RadixCacheManager`` runs the lifecycle of each request on the tree. With
the insert rule ``finish``, a request enters the tree when it finishes, as
Algorithm 1 in Appendix A.2 of the paper inserts finished requests. With
the lab rule ``prefill``, the prompt enters the tree right after its
prefill, as the Day 87 block cache keys a full block after prefill.
"""

from __future__ import annotations

import heapq
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .prefix_cache_blocks import MAX_TOKEN_ID, PrefixCacheError
from .prefix_cache_lifecycle import MAX_REQUEST_TOKENS, kv_stand_in
from .prefix_cache_lifecycle import require_request_id as _request_id

MAX_CAPACITY = 1 << 22
INSERT_RULES = ("finish", "prefill")
ROOT_ID = 0


class RadixCacheError(PrefixCacheError):
    """Raised when a radix cache input or operation breaks the cache contract."""


class RadixCacheCheckError(RadixCacheError):
    """Raised when a simulated run reads KV that a run with no cache would not."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RadixCacheError(message)


def require_count(value: object, name: str, low: int, high: int) -> int:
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
        and len(value) <= MAX_REQUEST_TOKENS
        and all(type(token) is int and 0 <= token <= MAX_TOKEN_ID for token in value),
        f"{name} must be a tuple of at most {MAX_REQUEST_TOKENS} token ids",
    )
    return value


def require_request_id(value: object) -> str:
    try:
        return _request_id(value)
    except PrefixCacheError as error:
        raise RadixCacheError(str(error)) from error


def edge_text(tokens: Sequence[int]) -> str:
    """Write a run of token ids as ranges, such as "1-6,11-14"."""

    require(bool(tokens), "an edge holds at least one token")
    runs: list[tuple[int, int]] = []
    start = last = tokens[0]
    for token in tokens[1:]:
        if token == last + 1:
            last = token
            continue
        runs.append((start, last))
        start = last = token
    runs.append((start, last))
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


class _Node:
    __slots__ = ("node_id", "parent", "tokens", "kv", "children", "refs", "stamp")

    def __init__(
        self,
        node_id: int,
        parent: _Node | None,
        tokens: tuple[int, ...],
        kv: tuple[bytes, ...],
        stamp: int,
    ) -> None:
        self.node_id = node_id
        self.parent = parent
        self.tokens = tokens
        self.kv = kv
        self.children: dict[int, _Node] = {}
        self.refs = 0
        self.stamp = stamp


@dataclass(frozen=True)
class Peek:
    """What a match would find, read without a change to the tree.

    ``unprotected`` counts the matched tokens in nodes at count zero: a lock
    on the match would move them out of the evictable tokens.
    """

    tokens: int
    unprotected: int


@dataclass(frozen=True)
class Split:
    """One node cut in two: the upper part keeps the head of the edge."""

    upper: tuple[int, ...]
    lower: tuple[int, ...]


@dataclass(frozen=True)
class Match:
    """The node where a match ends, its length, its KV and the split it made."""

    node_id: int
    tokens: int
    kv: tuple[bytes, ...]
    splits: tuple[Split, ...]


@dataclass(frozen=True)
class Inserted:
    """The node where an insert ends and the held tokens it kept or freed."""

    node_id: int
    new_tokens: int
    duplicate_tokens: int
    splits: tuple[Split, ...]


class RadixTree:
    """The radix tree, its reference counts, its LRU stamps and the token pool.

    The pool holds ``capacity`` tokens. Tree tokens and the private tokens of
    running requests share it, as Section 3 of the paper says. Every refused
    step raises RadixCacheError and leaves the tree as it was.
    """

    def __init__(self, capacity: int) -> None:
        require_count(capacity, "capacity", 1, MAX_CAPACITY)
        self._capacity = capacity
        self._root = _Node(ROOT_ID, None, (), (), 0)
        self._nodes: dict[int, _Node] = {ROOT_ID: self._root}
        self._next_id = ROOT_ID + 1
        self._clock = 0
        self._tree = 0
        self._protected = 0
        self._private = 0
        self.splits = 0
        self.evicted_nodes = 0
        self.evicted_tokens = 0
        self.duplicate_tokens = 0
        self.peak_used = 0
        self.peak_cached = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def clock(self) -> int:
        return self._clock

    def tree_tokens(self) -> int:
        return self._tree

    def protected_tokens(self) -> int:
        return self._protected

    def private_tokens(self) -> int:
        return self._private

    def free_tokens(self) -> int:
        return self._capacity - self._tree - self._private

    def evictable_tokens(self) -> int:
        """Return the tree tokens at count zero.

        A child is never held by more requests than its parent, so each such
        token lies in a subtree that leaf-first eviction can remove whole.
        """

        return self._tree - self._protected

    def node_count(self) -> int:
        """Return the nodes of the tree, without the root."""

        return len(self._nodes) - 1

    def _note(self) -> None:
        # Only a lock, a reservation or an insert can raise a peak.
        self.peak_used = max(self.peak_used, self._protected + self._private)
        self.peak_cached = max(self.peak_cached, self._tree + self._private)

    def _node(self, node_id: object) -> _Node:
        require(
            type(node_id) is int and node_id in self._nodes,
            "node_id must name a node of the tree",
        )
        return self._nodes[node_id]

    def _descend(self, tokens: tuple[int, ...]) -> tuple[list[tuple[_Node, int]], int]:
        """Return each node that ``tokens`` follow, with its matched tokens."""

        steps: list[tuple[_Node, int]] = []
        node, index = self._root, 0
        while index < len(tokens):
            child = node.children.get(tokens[index])
            if child is None:
                break
            edge = child.tokens
            limit = min(len(edge), len(tokens) - index)
            # One slice compare covers a whole edge; a token walk finds a split.
            if tokens[index : index + limit] == edge[:limit]:
                common = limit
            else:
                common = 1
                while edge[common] == tokens[index + common]:
                    common += 1
            steps.append((child, common))
            index += common
            if common < len(edge):
                break
            node = child
        return steps, index

    def peek(self, tokens: tuple[int, ...]) -> Peek:
        """Return the length of the longest cached prefix of ``tokens``."""

        require_tokens(tokens)
        steps, length = self._descend(tokens)
        unprotected = sum(common for node, common in steps if node.refs == 0)
        return Peek(length, unprotected)

    def _split(self, node: _Node, offset: int) -> _Node:
        """Cut ``node`` after ``offset`` tokens; it keeps its id and its tail.

        The new upper node takes the head, the count and the stamp, so every
        request that holds ``node`` still holds the whole path to its end.
        """

        upper = _Node(
            self._next_id,
            node.parent,
            node.tokens[:offset],
            node.kv[:offset],
            node.stamp,
        )
        self._next_id += 1
        upper.refs = node.refs
        node.parent.children[node.tokens[0]] = upper
        node.tokens, node.kv = node.tokens[offset:], node.kv[offset:]
        node.parent = upper
        upper.children[node.tokens[0]] = node
        self._nodes[upper.node_id] = upper
        self.splits += 1
        return upper

    def match(self, tokens: tuple[int, ...]) -> Match:
        """Find the longest cached prefix, split its last node, stamp its path.

        A match never changes what the tree caches: a split only adds a node
        boundary inside one edge.
        """

        require_tokens(tokens)
        self._clock += 1
        steps, length = self._descend(tokens)
        node, kv, splits = self._root, [], []
        for child, common in steps:
            if common < len(child.tokens):
                lower = child.tokens[common:]
                child = self._split(child, common)
                splits.append(Split(child.tokens, lower))
            child.stamp = self._clock
            kv.extend(child.kv)
            node = child
        return Match(node.node_id, length, tuple(kv), tuple(splits))

    def insert(
        self, tokens: tuple[int, ...], kv: tuple[bytes, ...], held: int
    ) -> Inserted:
        """Add ``tokens`` and their KV; the caller held the last ``held`` of them.

        The held tokens leave the private pool. The ones that the tree lacked
        join it, and the ones that it already had are freed as duplicates.
        """

        require_tokens(tokens)
        require(
            type(kv) is tuple
            and len(kv) == len(tokens)
            and all(type(item) is bytes and item for item in kv),
            "kv must hold one nonempty stand-in for each token",
        )
        require_count(held, "held", 0, min(len(tokens), self._private))
        steps, index = self._descend(tokens)
        start = 0
        for child, common in steps:
            require(
                child.kv[:common] == kv[start : start + common],
                "an insert brings other KV for tokens that the tree caches",
            )
            start += common
        new = len(tokens) - index
        require(new <= held, "an insert adds tokens that the caller did not hold")
        self._clock += 1
        node, splits = self._root, []
        for child, common in steps:
            if common < len(child.tokens):
                lower = child.tokens[common:]
                child = self._split(child, common)
                splits.append(Split(child.tokens, lower))
            child.stamp = self._clock
            node = child
        if new:
            leaf = _Node(self._next_id, node, tokens[index:], kv[index:], self._clock)
            self._next_id += 1
            node.children[tokens[index]] = leaf
            self._nodes[leaf.node_id] = leaf
            self._tree += new
            node = leaf
        self._private -= held
        self.duplicate_tokens += held - new
        self._note()
        return Inserted(node.node_id, new, held - new, tuple(splits))

    def lock(self, node_id: int) -> None:
        """Count one more request on every node from ``node_id`` to the root."""

        node = self._node(node_id)
        while node is not self._root:
            if node.refs == 0:
                self._protected += len(node.tokens)
            node.refs += 1
            node = node.parent
        self._note()

    def unlock(self, node_id: int) -> None:
        """Count one request less on every node from ``node_id`` to the root."""

        node = self._node(node_id)
        path = []
        while node is not self._root:
            path.append(node)
            node = node.parent
        require(all(item.refs > 0 for item in path), "the path is not locked")
        for item in path:
            item.refs -= 1
            if item.refs == 0:
                self._protected -= len(item.tokens)

    def reserve(self, count: int) -> tuple[tuple[int, ...], ...]:
        """Take ``count`` private tokens, evicting LRU leaves if too few are free."""

        require_count(count, "count", 0, self._capacity)
        evicted: tuple[tuple[int, ...], ...] = ()
        if self.free_tokens() < count:
            require(
                count <= self.free_tokens() + self.evictable_tokens(),
                f"cannot reserve {count} tokens: {self.free_tokens()} are free and "
                f"{self.evictable_tokens()} are evictable",
            )
            evicted = self.evict(count - self.free_tokens())
        self._private += count
        self._note()
        return evicted

    def evict(self, count: int) -> tuple[tuple[int, ...], ...]:
        """Evict whole LRU leaves at count zero until ``count`` tokens are freed.

        A parent that loses its last child and has count zero becomes a leaf
        and joins the candidates. Return the edge of each evicted node.
        """

        require_count(count, "count", 0, MAX_CAPACITY)
        heap = [
            (node.stamp, node.node_id)
            for node in self._nodes.values()
            if node is not self._root and not node.children and node.refs == 0
        ]
        heapq.heapify(heap)
        freed = 0
        evicted: list[tuple[int, ...]] = []
        while freed < count and heap:
            _, node_id = heapq.heappop(heap)
            node = self._nodes.pop(node_id)
            parent = node.parent
            del parent.children[node.tokens[0]]
            self._tree -= len(node.tokens)
            freed += len(node.tokens)
            evicted.append(node.tokens)
            self.evicted_nodes += 1
            self.evicted_tokens += len(node.tokens)
            if parent is not self._root and not parent.children and parent.refs == 0:
                heapq.heappush(heap, (parent.stamp, parent.node_id))
        return tuple(evicted)

    def path(self, node_id: int) -> tuple[tuple[int, ...], tuple[bytes, ...]]:
        """Return the tokens and the KV from the root down to ``node_id``."""

        node = self._node(node_id)
        parts = []
        while node is not self._root:
            parts.append(node)
            node = node.parent
        tokens: list[int] = []
        kv: list[bytes] = []
        for item in reversed(parts):
            tokens.extend(item.tokens)
            kv.extend(item.kv)
        return tuple(tokens), tuple(kv)

    def refs(self) -> dict[int, int]:
        """Return the count of every node, by node id."""

        return {
            node_id: node.refs
            for node_id, node in self._nodes.items()
            if node is not self._root
        }

    def ancestors(self, node_id: int) -> tuple[int, ...]:
        """Return the ids from ``node_id`` up to the root, the root excluded."""

        node, found = self._node(node_id), []
        while node is not self._root:
            found.append(node.node_id)
            node = node.parent
        return tuple(found)

    def content(self) -> tuple[tuple[tuple[int, ...], tuple[bytes, ...]], ...]:
        """Return every root-to-leaf path with its KV, sorted.

        A split does not change this view, so it is the cached content.
        """

        found = []
        for node in self._nodes.values():
            if node is not self._root and not node.children:
                found.append(self.path(node.node_id))
        return tuple(sorted(found))

    def render(self) -> str:
        """Write the tree as nested edges; "@n" marks a node that n requests hold."""

        def text(node: _Node) -> str:
            mark = f"@{node.refs}" if node.refs else ""
            inner = " ".join(text(node.children[k]) for k in sorted(node.children))
            return f"{edge_text(node.tokens)}{mark}" + (f"{{{inner}}}" if inner else "")

        root = self._root
        return " ".join(text(root.children[k]) for k in sorted(root.children)) or "-"

    def check(self, *, content: bool = False) -> None:
        """Raise RadixCacheError if the tree breaks any of its invariants.

        Each child sits under the first token of its edge, holds one stand-in
        for each token, is held by no more requests than its parent and was
        not used after it. The token counts must add up within the pool, and
        no two leaves share a stamp. With ``content``, each stand-in must
        follow from the one before it on its path, as in a run with no cache.
        """

        tree = protected = 0
        leaf_stamps: list[int] = []
        seen = 1
        stack: list[tuple[_Node, bytes]] = [(self._root, b"")]
        while stack:
            node, last = stack.pop()
            for first, child in node.children.items():
                seen += 1
                require(
                    child.parent is node
                    and self._nodes.get(child.node_id) is child
                    and bool(child.tokens)
                    and child.tokens[0] == first
                    and len(child.kv) == len(child.tokens),
                    f"node {child.node_id} is not linked under its first token",
                )
                require(
                    child.refs >= 0 and child.stamp <= self._clock,
                    f"node {child.node_id} has a bad count or stamp",
                )
                if node is not self._root:
                    require(
                        child.refs <= node.refs,
                        f"node {child.node_id} is held more than its parent",
                    )
                    require(
                        child.stamp <= node.stamp,
                        f"node {child.node_id} was used after its parent",
                    )
                tree += len(child.tokens)
                protected += len(child.tokens) if child.refs else 0
                previous = last
                if content:
                    for token, stand_in in zip(child.tokens, child.kv):
                        previous = kv_stand_in(previous, token)
                        require(
                            stand_in == previous,
                            f"node {child.node_id} holds KV that a cold run lacks",
                        )
                stack.append((child, child.kv[-1]))
                if not child.children:
                    leaf_stamps.append(child.stamp)
        require(seen == len(self._nodes), "a node is missing from the tree")
        require(tree == self._tree, "the tree token count drifted")
        require(protected == self._protected, "the protected token count drifted")
        require(
            self._private >= 0 and self._tree + self._private <= self._capacity,
            "the pool holds more tokens than its capacity",
        )
        require(len(set(leaf_stamps)) == len(leaf_stamps), "two leaves share a stamp")
        require(
            self.peak_used >= self._protected + self._private
            and self.peak_cached >= self._tree + self._private,
            "a peak is below the current use",
        )


@dataclass(frozen=True)
class RadixPlan:
    """What admitting one prompt would take, before anything changes."""

    prompt_tokens: int
    hit_tokens: int
    unprotected_hit_tokens: int

    @property
    def computed_tokens(self) -> int:
        return self.prompt_tokens - self.hit_tokens


@dataclass(frozen=True)
class RadixAdmission:
    """The match, the allocation and the prefill of one request, as they happened."""

    request_id: str
    prompt_tokens: int
    hit_tokens: int
    computed_tokens: int
    splits: tuple[Split, ...]
    evicted: tuple[tuple[int, ...], ...]
    inserted_tokens: int
    duplicate_tokens: int


@dataclass(frozen=True)
class RadixDecode:
    """One appended token and the leaves that its slot evicted."""

    request_id: str
    position: int
    evicted: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class RadixRelease:
    """The insert at finish: the tokens that joined the tree and the duplicates."""

    request_id: str
    inserted_tokens: int
    duplicate_tokens: int
    splits: tuple[Split, ...]


@dataclass(frozen=True)
class RadixStats:
    """Token and node counts of one radix cache over its whole run.

    The hit rate is cached prompt tokens over prompt tokens, as Section 3 of
    the paper defines it.
    """

    requests: int
    query_tokens: int
    hit_tokens: int
    computed_prefill_tokens: int
    decode_tokens: int
    splits: int
    evicted_nodes: int
    evicted_tokens: int
    duplicate_tokens: int
    peak_used_tokens: int
    peak_cached_tokens: int

    @property
    def hit_rate(self) -> Fraction:
        if self.query_tokens == 0:
            return Fraction(0)
        return Fraction(self.hit_tokens, self.query_tokens)


class _Request:
    __slots__ = ("tokens", "kv", "node_id", "held")

    def __init__(
        self, tokens: list[int], kv: list[bytes], node_id: int, held: int
    ) -> None:
        self.tokens = tokens
        self.kv = kv
        self.node_id = node_id
        self.held = held


class RadixCacheManager:
    """The requests that share one radix tree, stage by stage.

    A request locks the end of its match before it takes tokens, so its own
    allocation cannot evict its hit. Every refused step raises
    RadixCacheError before it changes anything.
    """

    def __init__(self, capacity: int, insert_rule: str = "finish") -> None:
        require(insert_rule in INSERT_RULES, f"insert_rule must be in {INSERT_RULES}")
        self._tree = RadixTree(capacity)
        self._rule = insert_rule
        self._live: dict[str, _Request] = {}
        self._requests = self._query = self._hits = self._decoded = 0

    @property
    def tree(self) -> RadixTree:
        return self._tree

    @property
    def insert_rule(self) -> str:
        return self._rule

    def live(self) -> tuple[str, ...]:
        return tuple(self._live)

    def _request(self, request_id: str) -> _Request:
        require(request_id in self._live, f"request {request_id!r} is not live")
        return self._live[request_id]

    def held_tokens(self, request_id: str) -> int:
        """Return the private tokens of one running request."""

        return self._request(request_id).held

    def kv_content(self, request_id: str) -> tuple[bytes, ...]:
        """Return the KV stand-ins that one request reads: its hit, then its own."""

        return tuple(self._request(request_id).kv)

    def stats(self) -> RadixStats:
        tree = self._tree
        return RadixStats(
            requests=self._requests,
            query_tokens=self._query,
            hit_tokens=self._hits,
            computed_prefill_tokens=self._query - self._hits,
            decode_tokens=self._decoded,
            splits=tree.splits,
            evicted_nodes=tree.evicted_nodes,
            evicted_tokens=tree.evicted_tokens,
            duplicate_tokens=tree.duplicate_tokens,
            peak_used_tokens=tree.peak_used,
            peak_cached_tokens=tree.peak_cached,
        )

    def _prompt(self, prompt: object) -> tuple[int, ...]:
        require_tokens(prompt, "prompt")
        require(len(prompt) >= 1, "a prompt holds at least one token")
        return prompt

    def plan(self, prompt: tuple[int, ...]) -> RadixPlan:
        """Return the hit that admitting ``prompt`` would get now, read-only."""

        prompt = self._prompt(prompt)
        peek = self._tree.peek(prompt[:-1])
        return RadixPlan(len(prompt), peek.tokens, peek.unprotected)

    def available_tokens(self, plan: RadixPlan) -> int:
        """Return the tokens that a request with ``plan`` could take after its lock."""

        tree = self._tree
        return (
            tree.free_tokens() + tree.evictable_tokens() - plan.unprotected_hit_tokens
        )

    def admit(self, request_id: str, prompt: tuple[int, ...]) -> RadixAdmission:
        """Match, lock, allocate and prefill one prompt."""

        require_request_id(request_id)
        require(request_id not in self._live, f"request {request_id!r} is live")
        plan = self.plan(prompt)
        require(
            plan.computed_tokens <= self.available_tokens(plan),
            f"admission needs {plan.computed_tokens} tokens and "
            f"{self.available_tokens(plan)} are available",
        )
        tree = self._tree
        match = tree.match(prompt[:-1])
        tree.lock(match.node_id)
        evicted = tree.reserve(plan.computed_tokens)
        kv = list(match.kv)
        previous = kv[-1] if kv else b""
        for token in prompt[match.tokens :]:
            previous = kv_stand_in(previous, token)
            kv.append(previous)
        node_id, held, splits = match.node_id, plan.computed_tokens, match.splits
        inserted = duplicate = 0
        if self._rule == "prefill":
            done = tree.insert(prompt, tuple(kv), held)
            tree.lock(done.node_id)
            tree.unlock(node_id)
            node_id, held = done.node_id, 0
            inserted, duplicate = done.new_tokens, done.duplicate_tokens
            splits += done.splits
        self._live[request_id] = _Request(list(prompt), kv, node_id, held)
        self._requests += 1
        self._query += len(prompt)
        self._hits += match.tokens
        return RadixAdmission(
            request_id=request_id,
            prompt_tokens=len(prompt),
            hit_tokens=match.tokens,
            computed_tokens=plan.computed_tokens,
            splits=splits,
            evicted=evicted,
            inserted_tokens=inserted,
            duplicate_tokens=duplicate,
        )

    def decode(self, request_id: str, token: int) -> RadixDecode:
        """Append the KV of one output token in a new private slot."""

        request = self._request(request_id)
        require_tokens((token,), "token")
        require(len(request.tokens) < MAX_REQUEST_TOKENS, "the request is at its limit")
        evicted = self._tree.reserve(1)
        request.kv.append(kv_stand_in(request.kv[-1], token))
        request.tokens.append(token)
        request.held += 1
        self._decoded += 1
        return RadixDecode(request_id, len(request.tokens) - 1, evicted)

    def finish(self, request_id: str) -> RadixRelease:
        """Insert the whole request into the tree, then drop its lock.

        Algorithm 1 drops the lock first and inserts next. Neither step
        evicts or stamps for the other, so both orders end in one state.
        """

        request = self._request(request_id)
        done = self._tree.insert(tuple(request.tokens), tuple(request.kv), request.held)
        self._tree.unlock(request.node_id)
        del self._live[request_id]
        return RadixRelease(
            request_id, done.new_tokens, done.duplicate_tokens, done.splits
        )

    def evict(self, count: int) -> tuple[tuple[int, ...], ...]:
        """Evict LRU leaves that no request holds until ``count`` tokens are freed."""

        return self._tree.evict(count)

    def check(self, *, content: bool = False) -> None:
        """Raise RadixCacheError if the tree or any request breaks an invariant.

        The tree must pass its own check. Each node's count must equal the live
        requests whose locked path holds it. Each request must hold its tokens
        as the path to its lock and then its private tail. With ``content``,
        each request must read the KV of a cold run of its tokens.
        """

        tree = self._tree
        tree.check(content=content)
        holders = Counter(
            node_id
            for request in self._live.values()
            for node_id in tree.ancestors(request.node_id)
        )
        for node_id, refs in tree.refs().items():
            require(
                refs == holders[node_id],
                f"node {node_id}: its count is not the number of its holders",
            )
        require(
            sum(request.held for request in self._live.values())
            == tree.private_tokens(),
            "the private token count drifted",
        )
        for request_id, request in self._live.items():
            tokens, kv = tree.path(request.node_id)
            require(
                tokens == tuple(request.tokens[: len(tokens)])
                and len(tokens) + request.held == len(request.tokens)
                and kv == tuple(request.kv[: len(kv)]),
                f"{request_id}: its lock and its tail do not cover its tokens",
            )
            if content:
                previous = b""
                for token, stand_in in zip(request.tokens, request.kv):
                    previous = kv_stand_in(previous, token)
                    require(
                        stand_in == previous,
                        f"{request_id}: its KV differs from a cold run",
                    )
        stats = self.stats()
        require(
            stats.hit_tokens + stats.computed_prefill_tokens == stats.query_tokens,
            "hit and computed tokens do not add up to the prompt tokens",
        )


@dataclass(frozen=True)
class ExampleStep:
    """One step of the worked example: an operation on one request, or an eviction."""

    time: int
    operation: str
    request_id: str | None
    tokens: tuple[int, ...]
    count: int


# The worked example follows the shape of Figure 3 of the paper with token ids
# in place of text, in a pool of 22 tokens with the insert rule "finish". The
# system prompt is 1-6. Chat 1 sends 11-12 and gets 13-14, then sends 21-22 and
# gets 23-24. Chat 2 sends 31-32 and gets 33-34. A few-shot prompt 41-48 gets
# 49-50. Request r5 sends the whole of chat 2 again, so its prompt is cached
# in full. Step 16 is an explicit eviction.
EXAMPLE_CAPACITY = 22
EXAMPLE_INSERT_RULE = "finish"
_S = tuple(range(1, 7))
EXAMPLE_STEPS = (
    ExampleStep(1, "admit", "r1", _S + (11, 12), 0),
    ExampleStep(2, "decode", "r1", (13, 14), 0),
    ExampleStep(3, "finish", "r1", (), 0),
    ExampleStep(4, "admit", "r2", _S + (11, 12, 13, 14, 21, 22), 0),
    ExampleStep(5, "decode", "r2", (23, 24), 0),
    ExampleStep(6, "finish", "r2", (), 0),
    ExampleStep(7, "admit", "r3", _S + (31, 32), 0),
    ExampleStep(8, "admit", "r4", tuple(range(41, 49)), 0),
    ExampleStep(9, "decode", "r4", (49, 50), 0),
    ExampleStep(10, "decode", "r3", (33, 34), 0),
    ExampleStep(11, "finish", "r3", (), 0),
    ExampleStep(12, "finish", "r4", (), 0),
    ExampleStep(13, "admit", "r5", _S + (31, 32, 33, 34), 0),
    ExampleStep(14, "decode", "r5", (35,), 0),
    ExampleStep(15, "finish", "r5", (), 0),
    ExampleStep(
        16,
        "evict",
        None,
        (),
        5,
    ),
)


@dataclass(frozen=True)
class ExampleTrace:
    """One replayed step: its result and the tree and pool right after it."""

    step: ExampleStep
    result: object
    tree: str
    free_tokens: int
    evictable_tokens: int
    protected_tokens: int
    private_tokens: int


def replay_example(
    steps: tuple[ExampleStep, ...] = EXAMPLE_STEPS,
) -> tuple[RadixCacheManager, tuple[ExampleTrace, ...]]:
    """Run the example steps; check every invariant and the KV after each one."""

    manager = RadixCacheManager(EXAMPLE_CAPACITY, EXAMPLE_INSERT_RULE)
    tree = manager.tree
    trace: list[ExampleTrace] = []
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
            raise RadixCacheError(f"unknown example operation {step.operation!r}")
        manager.check(content=True)
        trace.append(
            ExampleTrace(
                step=step,
                result=result,
                tree=tree.render(),
                free_tokens=tree.free_tokens(),
                evictable_tokens=tree.evictable_tokens(),
                protected_tokens=tree.protected_tokens(),
                private_tokens=tree.private_tokens(),
            )
        )
    return manager, tuple(trace)
