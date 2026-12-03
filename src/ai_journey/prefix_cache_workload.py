"""Seeded synthetic workloads for the prefix cache, and their closed-loop runs.

Three workloads share prompt prefixes in three ways:

* shared-system-prompt: every request starts with one system prompt and then
  adds a short user message;
* multi-turn-chat: each turn of a conversation sends the whole history again,
  every earlier user message and output, and then a new user message;
* few-shot: each request picks one of a few task templates, an instruction
  and a fixed run of worked examples, and then adds its own query.

Every token id and length comes from SHA-256 counter blocks of a label and
the seed, so any Python makes the same streams without NumPy. The tokens are
synthetic: no tokenizer or model made them, and an output only stands in for
what a model would generate.

Each step of a run admits the oldest waiting requests that may start, up to
``max_running`` at a time and until one does not fit, and then decodes one
token for every running request, as continuous batching does. A chat turn
may start only after the previous turn of its conversation finishes, so a
later request can start before it: admission is not first in, first out. A
request fits only when the free blocks cover its whole life after the blocks
that running requests still need, so no decode lacks a block and nothing is
preempted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256
from typing import ClassVar

from .matmul_model_traffic import ratio_mapping
from .prefix_cache_blocks import (
    MAX_BLOCK_SIZE,
    MAX_BLOCKS,
    MAX_TOKEN_ID,
    require,
    require_int,
    require_tokens,
)
from .prefix_cache_lifecycle import (
    CacheStats,
    KVCacheManager,
    Prompt,
    cold_kv,
    require_request_id,
)

STREAM_LABEL = "ai-journey-prefix-cache"
MAX_SEED = (1 << 32) - 1
MAX_REQUESTS = 1024
MAX_PART_TOKENS = 1 << 14
MAX_RUNNING = 256
_LABEL = re.compile(r"[a-z0-9:-]{1,96}")


def stream_words(seed: int, label: str, count: int) -> tuple[int, ...]:
    """Return ``count`` 32-bit words from SHA-256 of "STREAM_LABEL:label:seed:n".

    Counter block n gives eight big-endian words, so each label is its own
    stream and a change of one label leaves every other stream as it was.
    """

    require_int(seed, "seed", 0, MAX_SEED)
    require(
        type(label) is str and _LABEL.fullmatch(label) is not None,
        "label must be a short lowercase label",
    )
    require_int(count, "count", 0, MAX_PART_TOKENS)
    words: list[int] = []
    counter = 0
    while len(words) < count:
        text = f"{STREAM_LABEL}:{label}:{seed}:{counter}"
        digest = sha256(text.encode("ascii")).digest()
        words.extend(int.from_bytes(digest[i : i + 4], "big") for i in range(0, 32, 4))
        counter += 1
    return tuple(words[:count])


def draw_tokens(seed: int, label: str, count: int, vocab: int) -> tuple[int, ...]:
    """Return ``count`` token ids, each one word of the stream modulo ``vocab``."""

    require_int(vocab, "vocab_size", 2, MAX_TOKEN_ID + 1)
    return tuple(word % vocab for word in stream_words(seed, label, count))


def draw_length(seed: int, label: str, low: int, high: int) -> int:
    """Return one length in [low, high]: low + the first word mod the span."""

    require(type(low) is int and type(high) is int and low <= high, "bad range")
    return low + stream_words(seed, label, 1)[0] % (high - low + 1)


@dataclass(frozen=True)
class TokenRange:
    """An inclusive range of token counts for one part of a request."""

    low: int
    high: int

    def __post_init__(self) -> None:
        require_int(self.low, "range low", 1, MAX_PART_TOKENS)
        require_int(self.high, "range high", self.low, MAX_PART_TOKENS)

    def draw(self, seed: int, label: str) -> int:
        return draw_length(seed, label, self.low, self.high)

    def to_mapping(self) -> list[int]:
        return [self.low, self.high]


@dataclass(frozen=True)
class RequestSpec:
    """One request of a workload: its prompt, its fixed output and what it waits for."""

    request_id: str
    prompt: tuple[int, ...]
    output: tuple[int, ...]
    after: str | None

    def __post_init__(self) -> None:
        require_request_id(self.request_id)
        require(bool(require_tokens(self.prompt, "prompt")), "a prompt is empty")
        require(bool(require_tokens(self.output, "output")), "an output is empty")
        require(
            self.after is None or require_request_id(self.after) != self.request_id,
            "a request cannot wait for itself",
        )

    @property
    def total_tokens(self) -> int:
        return len(self.prompt) + len(self.output)


def _tokens(seed: int, vocab: int, label: str, size: TokenRange) -> tuple[int, ...]:
    return draw_tokens(seed, label, size.draw(seed, f"{label}-length"), vocab)


@dataclass(frozen=True)
class SharedSystemPrompt:
    """Every request sends one system prompt, then its own user message."""

    requests: int
    system_tokens: int
    user_tokens: TokenRange
    output_tokens: TokenRange
    name: ClassVar[str] = "shared-system-prompt"

    def __post_init__(self) -> None:
        require_int(self.requests, "requests", 1, MAX_REQUESTS)
        require_int(self.system_tokens, "system_tokens", 1, MAX_PART_TOKENS)
        for part in (self.user_tokens, self.output_tokens):
            require(type(part) is TokenRange, "token counts must be TokenRange")

    @property
    def max_request_tokens(self) -> int:
        return self.system_tokens + self.user_tokens.high + self.output_tokens.high

    def build(self, seed: int, vocab: int) -> tuple[RequestSpec, ...]:
        label = self.name
        system = draw_tokens(seed, f"{label}:system", self.system_tokens, vocab)
        return tuple(
            RequestSpec(
                f"system-{index:03d}",
                system
                + _tokens(seed, vocab, f"{label}:user:{index}", self.user_tokens),
                _tokens(seed, vocab, f"{label}:output:{index}", self.output_tokens),
                None,
            )
            for index in range(self.requests)
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "requests": self.requests,
            "system_tokens": self.system_tokens,
            "user_tokens": self.user_tokens.to_mapping(),
            "output_tokens": self.output_tokens.to_mapping(),
        }


@dataclass(frozen=True)
class MultiTurnChat:
    """Each turn resends the whole history of its conversation, then a new message.

    Turns go out turn by turn across conversations, so the other
    conversations run between two turns of one, as on a shared server.
    """

    conversations: int
    turns: int
    first_user_tokens: TokenRange
    user_tokens: TokenRange
    output_tokens: TokenRange
    name: ClassVar[str] = "multi-turn-chat"

    def __post_init__(self) -> None:
        require_int(self.conversations, "conversations", 1, 64)
        require_int(self.turns, "turns", 1, 64)
        require(
            self.conversations * self.turns <= MAX_REQUESTS,
            f"a chat workload holds at most {MAX_REQUESTS} requests",
        )
        for part in (self.first_user_tokens, self.user_tokens, self.output_tokens):
            require(type(part) is TokenRange, "token counts must be TokenRange")

    @property
    def max_request_tokens(self) -> int:
        later = (self.turns - 1) * (self.user_tokens.high + self.output_tokens.high)
        return self.first_user_tokens.high + later + self.output_tokens.high

    def build(self, seed: int, vocab: int) -> tuple[RequestSpec, ...]:
        label = self.name
        turns: list[list[RequestSpec]] = [[] for _ in range(self.turns)]
        for chat in range(self.conversations):
            history: tuple[int, ...] = ()
            after = None
            for turn in range(self.turns):
                size = self.first_user_tokens if turn == 0 else self.user_tokens
                user = _tokens(seed, vocab, f"{label}:user:{chat}:{turn}", size)
                output = _tokens(
                    seed, vocab, f"{label}:output:{chat}:{turn}", self.output_tokens
                )
                request_id = f"chat-{chat:02d}-turn-{turn:02d}"
                turns[turn].append(
                    RequestSpec(request_id, history + user, output, after)
                )
                history = history + user + output
                after = request_id
        return tuple(spec for row in turns for spec in row)

    def to_mapping(self) -> dict[str, object]:
        return {
            "conversations": self.conversations,
            "turns": self.turns,
            "first_user_tokens": self.first_user_tokens.to_mapping(),
            "user_tokens": self.user_tokens.to_mapping(),
            "output_tokens": self.output_tokens.to_mapping(),
        }


@dataclass(frozen=True)
class FewShot:
    """Each request picks a task template of fixed examples, then adds its query."""

    requests: int
    templates: int
    instruction_tokens: int
    examples: int
    example_tokens: TokenRange
    query_tokens: TokenRange
    output_tokens: TokenRange
    name: ClassVar[str] = "few-shot"

    def __post_init__(self) -> None:
        require_int(self.requests, "requests", 1, MAX_REQUESTS)
        require_int(self.templates, "templates", 1, 64)
        require_int(self.instruction_tokens, "instruction_tokens", 1, MAX_PART_TOKENS)
        require_int(self.examples, "examples", 1, 64)
        for part in (self.example_tokens, self.query_tokens, self.output_tokens):
            require(type(part) is TokenRange, "token counts must be TokenRange")

    @property
    def max_request_tokens(self) -> int:
        shots = self.examples * self.example_tokens.high
        return (
            self.instruction_tokens
            + shots
            + self.query_tokens.high
            + self.output_tokens.high
        )

    def template(self, seed: int, vocab: int, index: int) -> tuple[int, ...]:
        """Return one template: its instruction and then its examples, in order."""

        label = f"{self.name}:template:{index}"
        tokens = draw_tokens(
            seed, f"{label}:instruction", self.instruction_tokens, vocab
        )
        for example in range(self.examples):
            tokens += _tokens(
                seed, vocab, f"{label}:example:{example}", self.example_tokens
            )
        return tokens

    def build(self, seed: int, vocab: int) -> tuple[RequestSpec, ...]:
        label = self.name
        templates = [self.template(seed, vocab, k) for k in range(self.templates)]
        requests = []
        for index in range(self.requests):
            choice = stream_words(seed, f"{label}:choice:{index}", 1)[0]
            requests.append(
                RequestSpec(
                    f"shot-{index:03d}",
                    templates[choice % self.templates]
                    + _tokens(seed, vocab, f"{label}:query:{index}", self.query_tokens),
                    _tokens(seed, vocab, f"{label}:output:{index}", self.output_tokens),
                    None,
                )
            )
        return tuple(requests)

    def to_mapping(self) -> dict[str, object]:
        return {
            "requests": self.requests,
            "templates": self.templates,
            "instruction_tokens": self.instruction_tokens,
            "examples": self.examples,
            "example_tokens": self.example_tokens.to_mapping(),
            "query_tokens": self.query_tokens.to_mapping(),
            "output_tokens": self.output_tokens.to_mapping(),
        }


Workload = SharedSystemPrompt | MultiTurnChat | FewShot
WORKLOAD_TYPES = (SharedSystemPrompt, MultiTurnChat, FewShot)
WORKLOAD_NAMES = tuple(kind.name for kind in WORKLOAD_TYPES)


@dataclass(frozen=True)
class CacheGrid:
    """The workloads, block sizes, cache sizes and batch limit of one grid.

    A cache size counts KV slots in tokens, so two block sizes compare at
    equal memory. Every request must fit the smallest cache on its own.
    """

    seed: int
    vocab_size: int
    block_sizes: tuple[int, ...]
    cache_tokens: tuple[int, ...]
    max_running: int
    workloads: tuple[Workload, ...]

    def __post_init__(self) -> None:
        require_int(self.seed, "seed", 0, MAX_SEED)
        require_int(self.vocab_size, "vocab_size", 2, MAX_TOKEN_ID + 1)
        for name in ("block_sizes", "cache_tokens"):
            values = getattr(self, name)
            require(
                type(values) is tuple
                and 1 <= len(values) <= 4
                and all(type(v) is int and v >= 1 for v in values)
                and list(values) == sorted(set(values)),
                f"{name} must hold 1 to 4 increasing positive integers",
            )
        for size in self.block_sizes:
            require_int(size, "block size", 1, MAX_BLOCK_SIZE)
            for tokens in self.cache_tokens:
                require(
                    tokens % size == 0 and tokens // size <= MAX_BLOCKS,
                    f"cache size {tokens} must be a whole number of {size}-token "
                    f"blocks, at most {MAX_BLOCKS}",
                )
        require_int(self.max_running, "max_running", 1, MAX_RUNNING)
        require(
            type(self.workloads) is tuple
            and tuple(type(item) for item in self.workloads) == WORKLOAD_TYPES,
            f"workloads must be {WORKLOAD_NAMES}, in that order",
        )
        for workload in self.workloads:
            for size in self.block_sizes:
                blocks = -(-workload.max_request_tokens // size)
                require(
                    blocks <= self.cache_tokens[0] // size,
                    f"{workload.name}: a request of {workload.max_request_tokens} "
                    f"tokens does not fit {self.cache_tokens[0]} tokens of cache",
                )

    def to_mapping(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "vocab_size": self.vocab_size,
            "block_sizes": list(self.block_sizes),
            "cache_tokens": list(self.cache_tokens),
            "max_running": self.max_running,
            "workloads": {item.name: item.to_mapping() for item in self.workloads},
        }


@dataclass(frozen=True)
class RunResult:
    """The counts of one workload on one cache, and a digest of the KV it read."""

    workload: str
    block_size: int
    cache_tokens: int
    max_running: int
    steps: int
    admission_waits: int
    stats: CacheStats
    kv_sha256: str

    @property
    def cache_blocks(self) -> int:
        return self.cache_tokens // self.block_size

    def to_mapping(self) -> dict[str, object]:
        stats = self.stats
        return {
            "workload": self.workload,
            "block_size": self.block_size,
            "cache_tokens": self.cache_tokens,
            "cache_blocks": self.cache_blocks,
            "max_running": self.max_running,
            "requests": stats.requests,
            "steps": self.steps,
            "admission_waits": self.admission_waits,
            "prompt_tokens": stats.query_tokens,
            "hit_tokens": stats.hit_tokens,
            "computed_prefill_tokens": stats.computed_prefill_tokens,
            "decode_tokens": stats.decode_tokens,
            "hit_rate": ratio_mapping(stats.hit_rate),
            "peak_used_blocks": stats.peak_used_blocks,
            "peak_used_tokens": stats.peak_used_blocks * self.block_size,
            "peak_logical_blocks": stats.peak_logical_blocks,
            "evictions": stats.evictions,
            "duplicates": stats.duplicates,
            "kv_content_sha256": self.kv_sha256,
        }


def _blocks(tokens: int, size: int) -> int:
    return -(-tokens // size)


def _check_requests(requests: tuple[RequestSpec, ...]) -> dict[str, RequestSpec]:
    require(
        type(requests) is tuple
        and requests
        and all(type(item) is RequestSpec for item in requests),
        "requests must be a nonempty tuple of RequestSpec",
    )
    seen: dict[str, RequestSpec] = {}
    for spec in requests:
        require(spec.request_id not in seen, f"request {spec.request_id} repeats")
        require(
            spec.after is None or spec.after in seen,
            f"{spec.request_id} must wait for an earlier request",
        )
        seen[spec.request_id] = spec
    return seen


def content_digest(contents: list[bytes]) -> str:
    """Return SHA-256 over the per-request SHA-256 digests, in request order."""

    return sha256(b"".join(contents)).hexdigest()


def cold_kv_sha256(requests: tuple[RequestSpec, ...]) -> str:
    """Return the content digest that a run with no cache would read."""

    _check_requests(requests)
    return content_digest(
        [
            sha256(b"".join(cold_kv(spec.prompt + spec.output))).digest()
            for spec in requests
        ]
    )


def run_workload(
    requests: tuple[RequestSpec, ...],
    *,
    workload: str,
    block_size: int,
    cache_tokens: int,
    max_running: int,
) -> RunResult:
    """Serve ``requests`` on one cache and return the counts of the run.

    Each step first admits the oldest waiting requests that may start, until
    one does not fit, and then decodes one token for every running request.
    A request that finishes gives its KV digest and then its blocks back.
    """

    specs = _check_requests(requests)
    require(type(workload) is str and workload in WORKLOAD_NAMES, "unknown workload")
    require_int(block_size, "block_size", 1, MAX_BLOCK_SIZE)
    require_int(cache_tokens, "cache_tokens", block_size, MAX_BLOCKS * block_size)
    require(cache_tokens % block_size == 0, "cache_tokens must be whole blocks")
    require_int(max_running, "max_running", 1, MAX_RUNNING)
    manager = KVCacheManager(cache_tokens // block_size, block_size)
    for spec in requests:
        require(
            _blocks(spec.total_tokens, block_size) <= manager.pool.num_blocks,
            f"{spec.request_id} needs more blocks than the cache holds",
        )
    prompts = {spec.request_id: Prompt(spec.prompt, block_size) for spec in requests}
    waiting = list(requests)
    running: dict[str, int] = {}
    finished: set[str] = set()
    digests: dict[str, bytes] = {}
    steps = waits = 0
    while waiting or running:
        reserved = sum(
            _blocks(specs[name].total_tokens, block_size)
            - len(manager.block_table(name))
            for name in running
        )
        for spec in tuple(waiting):
            if len(running) >= max_running:
                break
            if spec.after is not None and spec.after not in finished:
                continue
            prompt = prompts[spec.request_id]
            later = _blocks(spec.total_tokens, block_size) - _blocks(
                len(spec.prompt), block_size
            )
            need = manager.plan(prompt).needed_free + later
            if need + reserved > manager.pool.free_count():
                waits += 1
                break
            manager.admit(spec.request_id, prompt)
            waiting.remove(spec)
            running[spec.request_id] = 0
            reserved += later
        require(bool(running), "no waiting request can start: the run is stuck")
        for name in tuple(running):
            spec = specs[name]
            manager.decode(name, spec.output[running[name]])
            running[name] += 1
            if running[name] == len(spec.output):
                digests[name] = sha256(b"".join(manager.kv_content(name))).digest()
                manager.finish(name)
                del running[name]
                finished.add(name)
        steps += 1
    manager.check()
    return RunResult(
        workload=workload,
        block_size=block_size,
        cache_tokens=cache_tokens,
        max_running=max_running,
        steps=steps,
        admission_waits=waits,
        stats=manager.stats(),
        kv_sha256=content_digest([digests[spec.request_id] for spec in requests]),
    )


def run_grid(grid: CacheGrid) -> tuple[RunResult, ...]:
    """Run every workload on every block size and cache size of the grid."""

    require(type(grid) is CacheGrid, "grid must be CacheGrid")
    results = []
    for workload in grid.workloads:
        requests = workload.build(grid.seed, grid.vocab_size)
        for block_size in grid.block_sizes:
            for cache_tokens in grid.cache_tokens:
                results.append(
                    run_workload(
                        requests,
                        workload=workload.name,
                        block_size=block_size,
                        cache_tokens=cache_tokens,
                        max_running=grid.max_running,
                    )
                )
    return tuple(results)
