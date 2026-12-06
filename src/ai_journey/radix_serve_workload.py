"""The four seeded workloads of the Day 89 lab, served by a real model.

Three workloads are the Day 87 prefix cache workloads of
``prefix_cache_workload``, with the same SHA-256 streams and labels:

- shared-system-prompt: every prompt is one system prompt and then a user
  message;
- few-shot: every prompt is one of a few templates, an instruction and a
  fixed run of worked examples, and then a query;
- multi-turn-chat: each turn resends the whole history of its conversation
  and then adds a new user message.

In the Day 87 simulation a drawn output stands in for each answer. Here the
model generates each answer, so a chat history must hold the tokens that
the model returned. So the chat builder asks a ``respond`` callback for the
output of each turn before it builds the next turn. The run passes the
reference generator, and the verifier passes the reference outputs of the
report. The draws of the user messages and of each output length are the
Day 87 draws.

The control workload shares no prefix: request ``i`` starts with token
``i``, and a seeded draw gives the rest. A request waits for the request
named by ``after``: each chat turn waits for the turn before it. The
requests of a chat go out turn by turn across conversations, as in Day 87.
Nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

from .memory_access_plan import canonical_json_bytes
from .prefix_cache_blocks import PrefixCacheError
from .prefix_cache_workload import (
    FewShot,
    MultiTurnChat,
    SharedSystemPrompt,
    draw_tokens,
)
from .radix_serve_config import (
    ControlPrompts,
    RadixServeConfig,
    RadixServeError,
    Workload,
)
from .serve_load_mix import LoadRequest

CONTROL_RULE = (
    "control request i: the prompt is (i,) + draw_tokens(seed, "
    "'control:prompt:{i}', n - 1, vocab) with n = prompt_tokens.draw(seed, "
    "'control:prompt:{i}-length'), and the output length is "
    "output_tokens.draw(seed, 'control:output:{i}-length')"
)
CHAT_RULE = (
    "chat c, turn t: the user message and the output length are the Day 87 "
    "draws of prefix_cache_workload.MultiTurnChat; the prompt is the history "
    "of chat c and then the user message; the history is every earlier prompt "
    "and the output that the model returned for it; turn t waits for turn t-1"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RadixServeError(message)


@dataclass(frozen=True)
class ServedRequest:
    """One request: its prompt, its output length and the request it waits for."""

    index: int
    request_id: str
    prompt: tuple[int, ...]
    output_tokens: int
    after: int | None

    def __post_init__(self) -> None:
        _require(type(self.index) is int and self.index >= 0, "bad request index")
        _require(
            type(self.prompt) is tuple
            and bool(self.prompt)
            and all(type(token) is int and token >= 0 for token in self.prompt),
            "a prompt must be a nonempty tuple of token ids",
        )
        _require(
            type(self.output_tokens) is int and self.output_tokens >= 2,
            "a request needs at least two output tokens",
        )
        _require(
            self.after is None
            or (type(self.after) is int and 0 <= self.after < self.index),
            "a request can wait only for an earlier request",
        )

    def load_request(self) -> LoadRequest:
        """The Day 87 record of this request, for its metric and reference code."""

        return LoadRequest(self.index, self.prompt, self.output_tokens)

    def to_mapping(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "prompt": list(self.prompt),
            "output_tokens": self.output_tokens,
            "after": self.after,
        }


@dataclass(frozen=True)
class BuiltWorkload:
    """The requests of one workload and the output that each one returned."""

    name: str
    requests: tuple[ServedRequest, ...]
    outputs: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        _require(
            len(self.requests) == len(self.outputs)
            and [request.index for request in self.requests]
            == list(range(len(self.requests))),
            "a workload needs one output for each request, in index order",
        )
        for request, output in zip(self.requests, self.outputs):
            _require(
                type(output) is tuple and len(output) == request.output_tokens,
                f"{request.request_id} needs an output of its declared length",
            )

    @property
    def prompt_tokens(self) -> int:
        return sum(len(request.prompt) for request in self.requests)

    @property
    def output_tokens(self) -> int:
        return sum(request.output_tokens for request in self.requests)

    def load_requests(self) -> tuple[LoadRequest, ...]:
        return tuple(request.load_request() for request in self.requests)


Respond = Callable[[ServedRequest], tuple[int, ...]]


def _answer(respond: Respond, request: ServedRequest, vocab: int) -> tuple[int, ...]:
    output = tuple(respond(request))
    _require(
        len(output) == request.output_tokens
        and all(type(token) is int and 0 <= token < vocab for token in output),
        f"{request.request_id}: the output must hold its declared count of "
        "in-vocabulary tokens",
    )
    return output


def _fixed_prompts(
    workload: SharedSystemPrompt | FewShot, seed: int, vocab: int
) -> list[ServedRequest]:
    try:
        built = workload.build(seed, vocab)
    except PrefixCacheError as error:
        raise RadixServeError(f"{workload.name}: {error}") from error
    return [
        ServedRequest(index, spec.request_id, spec.prompt, len(spec.output), None)
        for index, spec in enumerate(built)
    ]


def _control(workload: ControlPrompts, seed: int, vocab: int) -> list[ServedRequest]:
    requests = []
    for index in range(workload.requests):
        length = workload.prompt_tokens.draw(seed, f"control:prompt:{index}-length")
        rest = draw_tokens(seed, f"control:prompt:{index}", length - 1, vocab)
        output = workload.output_tokens.draw(seed, f"control:output:{index}-length")
        requests.append(
            ServedRequest(index, f"control-{index:03d}", (index, *rest), output, None)
        )
    return requests


def _chat(
    workload: MultiTurnChat, seed: int, vocab: int, respond: Respond
) -> BuiltWorkload:
    label = workload.name
    histories: list[tuple[int, ...]] = [() for _ in range(workload.conversations)]
    previous: list[int | None] = [None] * workload.conversations
    requests: list[ServedRequest] = []
    outputs: list[tuple[int, ...]] = []
    for turn in range(workload.turns):
        size = workload.first_user_tokens if turn == 0 else workload.user_tokens
        for chat in range(workload.conversations):
            name = f"{label}:user:{chat}:{turn}"
            user = draw_tokens(seed, name, size.draw(seed, f"{name}-length"), vocab)
            length = workload.output_tokens.draw(
                seed, f"{label}:output:{chat}:{turn}-length"
            )
            request = ServedRequest(
                len(requests),
                f"chat-{chat:02d}-turn-{turn:02d}",
                histories[chat] + user,
                length,
                previous[chat],
            )
            output = _answer(respond, request, vocab)
            requests.append(request)
            outputs.append(output)
            histories[chat] = request.prompt + output
            previous[chat] = request.index
    return BuiltWorkload(label, tuple(requests), tuple(outputs))


def build_workload(
    workload: Workload, seed: int, vocab: int, respond: Respond
) -> BuiltWorkload:
    """Draw one workload and take the output of each request from ``respond``."""

    if isinstance(workload, MultiTurnChat):
        return _chat(workload, seed, vocab, respond)
    if isinstance(workload, ControlPrompts):
        requests = _control(workload, seed, vocab)
    elif isinstance(workload, (SharedSystemPrompt, FewShot)):
        requests = _fixed_prompts(workload, seed, vocab)
    else:
        raise TypeError("unknown workload")
    outputs = tuple(_answer(respond, request, vocab) for request in requests)
    return BuiltWorkload(workload.name, tuple(requests), outputs)


def build_workloads(
    config: RadixServeConfig, respond: Respond
) -> tuple[BuiltWorkload, ...]:
    """Every workload of the config, in the fixed order of the lab."""

    if not isinstance(config, RadixServeConfig):
        raise TypeError("config must be a RadixServeConfig")
    spec = config.workloads
    return tuple(
        build_workload(item, spec.seed, config.model.vocab_size, respond)
        for item in spec.workloads
    )


def replay(outputs: tuple[tuple[int, ...], ...]) -> Respond:
    """A ``respond`` that returns given outputs, one for each request in order."""

    def respond(request: ServedRequest) -> tuple[int, ...]:
        _require(request.index < len(outputs), "more requests than outputs")
        return tuple(outputs[request.index])

    return respond


def workload_sha256(workload: BuiltWorkload) -> str:
    """SHA-256 of the canonical JSON list of every request of one workload."""

    return sha256(
        canonical_json_bytes([request.to_mapping() for request in workload.requests])
    ).hexdigest()


def outputs_sha256(outputs: tuple[tuple[int, ...], ...]) -> str:
    """SHA-256 of the canonical JSON list of every output token list."""

    return sha256(canonical_json_bytes([list(item) for item in outputs])).hexdigest()
