"""A thin batched decode loop with a slot KV cache around the lab decoder.

The repository's KV path, ``transformer_cache.generate_cached``, decodes a
batch of prompts of one length, and it hashes every weight twice in each
decode step to bind its cache to the model. A load test needs prompts of
many lengths in one batch, and requests that join and leave between
steps. So this module adds a loop of its own over the same
``transformer_lab.DecoderLanguageModel`` modules, and it changes no old
module:

- the cache holds ``B`` slots of ``slot_tokens`` keys and values in each
  layer, allocated once, as a static-shape engine does;
- a prefill runs the prompts that a tick admits, right-padded to the
  longest one. The causal mask keeps every pad after the real tokens, so
  no real position sees a pad, and the prefill writes its keys and values
  into the slots of those requests;
- a decode step runs all ``B`` slots, one token each. It writes each new
  key and value at the slot's position and masks every key after it. A
  free slot computes a row that nothing reads, as a padded static batch
  does;
- the next token is the argmax of the logits (greedy), and a tick ends
  when its tokens reach host memory as Python integers.

The equations follow ``transformer_cache.cached_attention`` and
``_forward_chunk`` for the pre-norm decoder, and the reference of every
run is ``generate_cached`` with ``top_k=1``, one request at a time on the
CPU. The load test requires each output to equal that reference token for
token.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .serve_load_config import MAX_BATCH, ModelSpec, ServeLoadError
from .serve_load_mix import LoadRequest, Schedule
from .transformer_cache import generate_cached
from .transformer_lab import DecoderLanguageModel, TransformerConfig

ENGINE_RULE = (
    "serve_load_engine.SlotEngine: B slots of slot_tokens keys and values in "
    "each layer; a decode step runs all B slots with one token each and masks "
    "every key after the slot position; a prefill runs the admitted prompts "
    "right-padded under the causal mask; the next token is the argmax"
)
TICK_RULE = (
    "a tick runs the decode step for its running requests, then the prefill "
    "for its admitted ones, then copies the new tokens to host memory with "
    "Tensor.tolist(), which waits for the device; the clock reads "
    "time.perf_counter_ns() at the start of the run and after each tick"
)
REFERENCE_RULE = (
    "transformer_cache.generate_cached(model, prompt, new_tokens=n, top_k=1, "
    "seed=0) on the CPU, one request at a time; every warmup and timed run "
    "must return each output equal to it token for token"
)
MARGIN_RULE = (
    "the smallest lead of a reference token over the largest other logit, "
    "from one full forward pass of the CPU model over each prompt and output; "
    "a run returns another token only after a numeric change larger than the "
    "lead"
)


def model_config(spec: ModelSpec) -> TransformerConfig:
    """The full ``TransformerConfig`` of a declared model; the rest are defaults."""

    if not isinstance(spec, ModelSpec):
        raise TypeError("spec must be a ModelSpec")
    return TransformerConfig(
        vocab_size=spec.vocab_size,
        block_size=spec.block_size,
        embedding_dim=spec.embedding_dim,
        head_count=spec.head_count,
        layer_count=spec.layer_count,
        feed_forward_expansion=spec.feed_forward_expansion,
        dropout=0.0,
    )


def build_model(spec: ModelSpec) -> DecoderLanguageModel:
    """Draw the seeded float32 CPU model; the caller's RNG state stays unchanged."""

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(spec.seed)
        model = DecoderLanguageModel(model_config(spec))
    return model.float().eval()


def _check_model(model: object) -> DecoderLanguageModel:
    if not isinstance(model, DecoderLanguageModel):
        raise TypeError("model must be a DecoderLanguageModel")
    config = model.config
    if (
        config.normalization_mode != "layer_norm"
        or config.normalization_placement != "pre"
        or config.dropout != 0
    ):
        raise ServeLoadError("the engine serves pre-norm layer_norm decoders only")
    if any(module.training for module in model.modules()):
        raise ServeLoadError("the engine needs the model in evaluation mode")
    return model


class SlotEngine:
    """Static slots of keys and values, and the two steps that use them."""

    def __init__(
        self, model: DecoderLanguageModel, *, slots: int, slot_tokens: int
    ) -> None:
        self.model = _check_model(model)
        config = model.config
        if type(slots) is not int or not 1 <= slots <= MAX_BATCH:
            raise ServeLoadError(f"slots must be an integer in [1, {MAX_BATCH}]")
        if type(slot_tokens) is not int or not 2 <= slot_tokens <= config.block_size:
            raise ServeLoadError("slot_tokens must be in [2, block_size]")
        weight = model.token_embedding.weight
        self.device = weight.device
        self.slots = slots
        self.slot_tokens = slot_tokens
        self.heads = config.head_count
        self.head_dim = config.head_dim
        self.width = config.embedding_dim
        self.scale = config.head_dim**-0.5
        shape = (slots, config.head_count, slot_tokens, config.head_dim)
        self.keys = tuple(
            torch.zeros(shape, dtype=weight.dtype, device=self.device)
            for _ in range(config.layer_count)
        )
        self.values = tuple(
            torch.zeros(shape, dtype=weight.dtype, device=self.device)
            for _ in range(config.layer_count)
        )
        self._rows = torch.arange(slots, device=self.device)
        self._key_index = torch.arange(slot_tokens, device=self.device)

    @property
    def kv_bytes(self) -> int:
        """Bytes of every key and value tensor that the slots allocate."""

        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*self.keys, *self.values)
        )

    @torch.inference_mode()
    def prefill(self, slots: Sequence[int], prompts: Sequence[Sequence[int]]) -> Tensor:
        """Run the admitted prompts; fill their slots; return their first tokens."""

        count = len(slots)
        if count == 0 or count != len(prompts) or len(set(slots)) != count:
            raise ServeLoadError("a prefill needs one distinct slot for each prompt")
        longest = max(len(prompt) for prompt in prompts)
        if min(len(prompt) for prompt in prompts) < 1 or longest >= self.slot_tokens:
            raise ServeLoadError("each prompt must leave room in its slot")
        model = self.model
        padded = torch.zeros((count, longest), dtype=torch.long)
        for row, prompt in enumerate(prompts):
            padded[row, : len(prompt)] = torch.tensor(prompt, dtype=torch.long)
        tokens = padded.to(self.device)
        where = torch.tensor(list(slots), dtype=torch.long).to(self.device)
        positions = torch.arange(longest, device=self.device)
        hidden = model.token_embedding(tokens) + model.position_embedding(positions)
        causal = model.blocks[0].attention.causal_mask[:longest, :longest]
        shape = (count, longest, self.heads, self.head_dim)
        for layer, block in enumerate(model.blocks):
            attention = block.attention
            projected = attention.query_key_value(block.attention_norm(hidden))
            query, key, value = (
                part.view(shape).transpose(1, 2) for part in projected.chunk(3, dim=-1)
            )
            self.keys[layer][where, :, :longest] = key
            self.values[layer][where, :, :longest] = value
            scores = query @ key.transpose(-2, -1) * self.scale
            weights = F.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
            attended = (weights @ value).transpose(1, 2).contiguous()
            hidden = hidden + attention.projection(
                attended.view(count, longest, self.width)
            )
            hidden = hidden + block.feed_forward(block.feed_forward_norm(hidden))
        last = torch.tensor([len(prompt) - 1 for prompt in prompts], dtype=torch.long)
        final = hidden[torch.arange(count, device=self.device), last.to(self.device)]
        return model.lm_head(model.final_norm(final)).argmax(dim=-1)

    @torch.inference_mode()
    def decode(self, tokens: Tensor, positions: Sequence[int]) -> Tensor:
        """Run one token in every slot at its position; return the next tokens."""

        if len(positions) != self.slots or any(
            not 0 <= position < self.slot_tokens for position in positions
        ):
            raise ServeLoadError("a decode step needs one position in each slot")
        model = self.model
        where = torch.tensor(list(positions), dtype=torch.long).to(self.device)
        hidden = (
            model.token_embedding(tokens) + model.position_embedding(where)
        ).unsqueeze(1)
        allowed = (self._key_index[None, :] <= where[:, None])[:, None, None, :]
        for layer, block in enumerate(model.blocks):
            attention = block.attention
            projected = attention.query_key_value(block.attention_norm(hidden))
            query, key, value = projected.chunk(3, dim=-1)
            query = query.view(self.slots, 1, self.heads, self.head_dim).transpose(1, 2)
            keys, values = self.keys[layer], self.values[layer]
            keys[self._rows, :, where] = key.view(self.slots, self.heads, self.head_dim)
            values[self._rows, :, where] = value.view(
                self.slots, self.heads, self.head_dim
            )
            scores = query @ keys.transpose(-2, -1) * self.scale
            weights = F.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
            attended = (weights @ values).transpose(1, 2).contiguous()
            hidden = hidden + attention.projection(
                attended.view(self.slots, 1, self.width)
            )
            hidden = hidden + block.feed_forward(block.feed_forward_norm(hidden))
        return model.lm_head(model.final_norm(hidden[:, 0])).argmax(dim=-1)


@dataclass(frozen=True)
class EngineRun:
    """The duration of each tick and the tokens that each request returned."""

    tick_ns: tuple[int, ...]
    outputs: tuple[tuple[int, ...], ...]


def run_schedule(
    engine: SlotEngine,
    requests: tuple[LoadRequest, ...],
    schedule: Schedule,
    *,
    clock: Callable[[], int] = time.perf_counter_ns,
) -> EngineRun:
    """Serve the mix tick by tick and time each tick on ``clock``."""

    if not isinstance(engine, SlotEngine) or not isinstance(schedule, Schedule):
        raise TypeError("run_schedule needs a SlotEngine and a Schedule")
    if engine.slots != schedule.batch_size:
        raise ServeLoadError("the engine must have one slot for each batch row")
    with torch.inference_mode():
        durations, outputs = _serve(engine, requests, schedule, clock)
    return EngineRun(tuple(durations), tuple(tuple(output) for output in outputs))


def _serve(
    engine: SlotEngine,
    requests: tuple[LoadRequest, ...],
    schedule: Schedule,
    clock: Callable[[], int],
) -> tuple[list[int], list[list[int]]]:
    slots = engine.slots
    last = torch.zeros(slots, dtype=torch.long, device=engine.device)
    positions = [0] * slots
    outputs: list[list[int]] = [[] for _ in requests]
    durations = []
    previous = clock()
    for tick in schedule.ticks:
        if tick.decoded:
            running = torch.zeros(slots, dtype=torch.bool)
            for index in tick.decoded:
                running[schedule.slots[index]] = True
            following = engine.decode(last, positions)
            last = torch.where(running.to(engine.device), following, last)
            for index in tick.decoded:
                positions[schedule.slots[index]] += 1
        if tick.admitted:
            where = [schedule.slots[index] for index in tick.admitted]
            prompts = [requests[index].prompt for index in tick.admitted]
            first = engine.prefill(where, prompts)
            last[torch.tensor(where, dtype=torch.long).to(engine.device)] = first
            for slot, prompt in zip(where, prompts):
                positions[slot] = len(prompt)
        values = last.tolist()
        now = clock()
        durations.append(now - previous)
        previous = now
        for index in (*tick.decoded, *tick.admitted):
            outputs[index].append(values[schedule.slots[index]])
        for index in tick.completed:
            positions[schedule.slots[index]] = 0
    return durations, outputs


def reference_outputs(
    model: DecoderLanguageModel, requests: tuple[LoadRequest, ...]
) -> tuple[tuple[int, ...], ...]:
    """Generate each request alone through the repository's KV path, greedily."""

    _check_model(model)
    if model.token_embedding.weight.device.type != "cpu":
        raise ServeLoadError("the reference runs on the CPU model")
    outputs = []
    for request in requests:
        prompt = torch.tensor([request.prompt], dtype=torch.long)
        generated = generate_cached(
            model, prompt, new_tokens=request.output_tokens, top_k=1, seed=0
        )
        outputs.append(tuple(generated[0, len(request.prompt) :].tolist()))
    return tuple(outputs)


@torch.inference_mode()
def reference_margin(
    model: DecoderLanguageModel,
    requests: tuple[LoadRequest, ...],
    outputs: tuple[tuple[int, ...], ...],
) -> float:
    """The smallest lead of a reference token over every other logit.

    One full forward pass of the CPU model over each prompt and output
    gives the logits at every reference token. The lead is the logit of
    that token minus the largest other logit. A lead below zero means that
    the full pass and the cached reference disagree on a token.
    """

    _check_model(model)
    smallest = None
    for request, output in zip(requests, outputs, strict=True):
        sequence = torch.tensor([[*request.prompt, *output[:-1]]], dtype=torch.long)
        logits, _ = model(sequence)
        chosen = logits[0, len(request.prompt) - 1 :]
        target = torch.tensor(output, dtype=torch.long)[:, None]
        others = chosen.scatter(1, target, float("-inf")).max(dim=-1).values
        lead = float((chosen.gather(1, target)[:, 0] - others).min())
        smallest = lead if smallest is None else min(smallest, lead)
    if smallest is None:
        raise ServeLoadError("a margin needs at least one request")
    return smallest


def model_on(model: DecoderLanguageModel, device: str) -> DecoderLanguageModel:
    """Return the model itself on the CPU, or an evaluation copy on ``device``."""

    _check_model(model)
    if device == "cpu":
        return model
    return copy.deepcopy(model).to(device).eval()
