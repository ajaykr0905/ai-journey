"""Greedy speculative decoding on the Day 87 slot engine, one request at a time.

``serve_load_engine.SlotEngine`` keeps one KV slot per request and runs a
prefill or a one-token decode step over it. Speculative decoding needs one
more step: run several tokens of one sequence in one forward pass over the
cache. ``VerifyEngine`` adds that step, ``extend``, and changes no old
module. ``extend`` writes the keys and values of its tokens at their
positions, masks every key after each query, and returns the argmax at each
position. The equations are those of ``SlotEngine.decode``.

One request runs as follows:

1. The target prefills the prompt and returns the first token. The draft
   model, when there is one, prefills the prompt into its own slot.
2. A drafter proposes ``d = min(k, r - 1)`` tokens or fewer, where ``r`` is
   the number of tokens that the request still needs.
3. The target runs the last accepted token and the ``d`` drafts in one
   ``extend`` pass. Its argmax at position ``i`` is the greedy token after
   draft ``i``.
4. The longest prefix of drafts that equals those argmax tokens is
   accepted, and the target token after it comes free: a correction after
   a rejection, or a bonus token when all drafts pass.
5. Each KV cache rolls back to the accepted prefix. The rollback moves the
   valid length only. The next pass writes over the stale rows before any
   query can see them, and the mask hides them until then.

With ``d = 0`` a step is one plain decode step. Plain greedy decoding is
this loop without a drafter. So every output must equal the greedy output
of the target, token for token, and the bench checks that for every
request of every pass.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .serve_load_engine import SlotEngine
from .spec_decode_config import NgramSpec, SpecDecodeError
from .spec_decode_mix import MixRequest
from .spec_decode_ngram import propose_ngram
from .transformer_lab import DecoderLanguageModel

DRAFTERS = ("none", "draft-model", "ngram")


class VerifyEngine(SlotEngine):
    """One KV slot, with a forward pass of several tokens over the cache."""

    def __init__(self, model: DecoderLanguageModel, *, slot_tokens: int) -> None:
        super().__init__(model, slots=1, slot_tokens=slot_tokens)
        self._positions = torch.arange(slot_tokens, device=self.device)

    def tokens(self, values: Sequence[int]) -> Tensor:
        """Copy host token ids to the device of the engine."""

        return torch.tensor(list(values), dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def extend(self, tokens: Tensor, start: int) -> Tensor:
        """Run ``tokens`` at positions ``start``.. over the cache; return argmax ids.

        Each query sees the keys at its own and earlier positions only, so
        rows after ``start + len(tokens) - 1`` never reach an output.
        """

        count = int(tokens.shape[0])
        if tokens.ndim != 1 or count < 1 or not 0 <= start <= self.slot_tokens - count:
            raise SpecDecodeError("an extend pass needs 1 or more tokens in the slot")
        model = self.model
        positions = self._positions[start : start + count]
        hidden = (
            model.token_embedding(tokens) + model.position_embedding(positions)
        ).unsqueeze(0)
        allowed = self._positions[None, :] <= positions[:, None]
        shape = (1, count, self.heads, self.head_dim)
        end = start + count
        for layer, block in enumerate(model.blocks):
            attention = block.attention
            projected = attention.query_key_value(block.attention_norm(hidden))
            query, key, value = (
                part.view(shape).transpose(1, 2) for part in projected.chunk(3, dim=-1)
            )
            keys, values = self.keys[layer], self.values[layer]
            keys[:, :, start:end] = key
            values[:, :, start:end] = value
            scores = query @ keys.transpose(-2, -1) * self.scale
            weights = F.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
            attended = (weights @ values).transpose(1, 2).contiguous()
            hidden = hidden + attention.projection(attended.view(1, count, self.width))
            hidden = hidden + block.feed_forward(block.feed_forward_norm(hidden))
        return model.lm_head(model.final_norm(hidden[0])).argmax(dim=-1)


class ModelDrafter:
    """A smaller seeded decoder that drafts greedily from its own KV slot.

    ``valid`` counts the context tokens whose keys and values the draft
    slot holds. A proposal first runs the context tokens after ``valid``:
    one token after a rejection, two after a full acceptance, because the
    last draft never ran through the draft model.
    """

    name = "draft-model"

    def __init__(self, engine: VerifyEngine) -> None:
        if not isinstance(engine, VerifyEngine):
            raise TypeError("a model drafter needs a VerifyEngine")
        self.engine = engine
        self.valid = 0

    def begin(self, prompt: Sequence[int]) -> None:
        self.engine.prefill([0], [prompt])
        self.valid = len(prompt)

    def propose(self, context: Sequence[int], width: int) -> list[int]:
        engine = self.engine
        pending = engine.tokens(context[self.valid :])
        drafts = [engine.extend(pending, self.valid)[-1:]]
        position = len(context)
        for _ in range(width - 1):
            drafts.append(engine.extend(drafts[-1], position))
            position += 1
        self.valid = len(context) + width - 1
        return torch.cat(drafts).tolist()

    def settle(self, valid: int) -> None:
        """Roll the draft slot back to the context tokens that stay valid."""

        self.valid = min(self.valid, valid)


class NgramDrafter:
    """Prompt lookup over the context, with no model and no cache."""

    name = "ngram"

    def __init__(self, window: NgramSpec, max_model_len: int) -> None:
        if not isinstance(window, NgramSpec):
            raise TypeError("an n-gram drafter needs an NgramSpec")
        self.window = window
        self.max_model_len = max_model_len

    def begin(self, prompt: Sequence[int]) -> None:
        del prompt

    def propose(self, context: Sequence[int], width: int) -> list[int]:
        return list(
            propose_ngram(
                context,
                min_n=self.window.prompt_lookup_min,
                max_n=self.window.prompt_lookup_max,
                k=width,
                max_model_len=self.max_model_len,
            )
        )

    def settle(self, valid: int) -> None:
        del valid


@dataclass(frozen=True)
class RequestRun:
    """The tokens of one request, its three times and its acceptance trace.

    ``draft_ns`` and ``verify_ns`` sum the two phases over every step, so
    ``ttft_ns + draft_ns + verify_ns`` is the end-to-end latency. Step ``s``
    drafted ``drafted[s]`` tokens and accepted ``accepted[s]`` of them. A
    plain step drafts none, and plain decoding has no draft phase.
    """

    tokens: tuple[int, ...]
    ttft_ns: int
    draft_ns: int
    verify_ns: int
    drafted: tuple[int, ...]
    accepted: tuple[int, ...]


def serve_request(
    target: VerifyEngine,
    drafter: ModelDrafter | NgramDrafter | None,
    request: MixRequest,
    draft_tokens: int,
    *,
    clock: Callable[[], int] = time.perf_counter_ns,
) -> RequestRun:
    """Decode one request greedily, with speculation when a drafter is given."""

    if not isinstance(target, VerifyEngine) or not isinstance(request, MixRequest):
        raise TypeError("serve_request needs a VerifyEngine and a MixRequest")
    if drafter is None and draft_tokens != 0:
        raise SpecDecodeError("plain decoding drafts no tokens")
    if drafter is not None and not 1 <= draft_tokens:
        raise SpecDecodeError("speculative decoding needs k >= 1")
    prompt = list(request.prompt)
    started = clock()
    first = target.prefill([0], [prompt])
    if drafter is not None:
        drafter.begin(prompt)
    output = first.tolist()
    previous = clock()
    ttft = previous - started
    position = len(prompt)
    draft_ns = verify_ns = 0
    drafted: list[int] = []
    accepted: list[int] = []
    while len(output) < request.output_tokens:
        width = min(draft_tokens, request.output_tokens - len(output) - 1)
        drafts: list[int] = []
        if drafter is not None:
            context = prompt + output
            if width > 0:
                drafts = drafter.propose(context, width)
            middle = clock()
            draft_ns += middle - previous
            previous = middle
        predicted = target.extend(target.tokens([output[-1], *drafts]), position)
        greedy = predicted.tolist()
        count = 0
        while count < len(drafts) and drafts[count] == greedy[count]:
            count += 1
        output.extend(drafts[:count])
        output.append(greedy[count])
        position += count + 1
        if drafter is not None:
            drafter.settle(position)
        drafted.append(len(drafts))
        accepted.append(count)
        now = clock()
        verify_ns += now - previous
        previous = now
    return RequestRun(
        tokens=tuple(output),
        ttft_ns=ttft,
        draft_ns=draft_ns,
        verify_ns=verify_ns,
        drafted=tuple(drafted),
        accepted=tuple(accepted),
    )


def serve_mix(
    target: VerifyEngine,
    drafter: ModelDrafter | NgramDrafter | None,
    requests: Sequence[MixRequest],
    draft_tokens: int,
    *,
    clock: Callable[[], int] = time.perf_counter_ns,
) -> tuple[RequestRun, ...]:
    """Serve the requests one after another: a closed loop at concurrency 1."""

    with torch.inference_mode():
        return tuple(
            serve_request(target, drafter, request, draft_tokens, clock=clock)
            for request in requests
        )
