"""Prefix KV reuse on the Day 87 slot engine, with a radix tree of tensors.

``serve_load_engine.SlotEngine`` keeps ``B`` slots of keys and values for
each layer, and its decode step stays as it is. This subclass changes two
things and no old module:

- all slots live in one tensor of shape ``(layers, 2, B, heads,
  slot_tokens, head_dim)``, and the per-layer key and value tensors of the
  Day 87 engine are views of it. So one copy moves the KV of a run of
  tokens, every layer at once, into or out of a slot;
- ``prefill_from`` starts each prompt at its hit. It writes the keys and
  values of the uncached suffix into the slot, and each suffix query
  attends to every key of its slot up to its own position: the cached
  prefix and the suffix. A hit of zero is a full prefill, so all three
  modes run the same code and differ only in their token counts.

The tree holds one KV tensor of shape ``(layers, 2, heads, tokens,
head_dim)`` for each edge. ``TensorPayloads`` splits and cuts these tensors
with ``clone``, so a payload never keeps the memory of evicted tokens, and
it counts the bytes of each storage. A pass serves one workload through
``radix_serve_schedule.ClosedLoop`` and times each tick. The scheduler, the
tree walks, the copies and the prefill all run inside the tick, as they
would in a server, and a tick ends when its tokens reach host memory.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .radix_serve_config import RadixServeError
from .radix_serve_schedule import ClosedLoop, new_tree
from .radix_serve_workload import BuiltWorkload
from .serve_load_engine import SlotEngine
from .transformer_lab import DecoderLanguageModel


class TensorPayloads:
    """KV tensors of shape (layers, 2, heads, tokens, head_dim) on one device."""

    def split(self, payload: Tensor, at: int) -> tuple[Tensor, Tensor]:
        return payload[:, :, :, :at].clone(), payload[:, :, :, at:].clone()

    def head(self, payload: Tensor, keep: int) -> Tensor:
        return payload[:, :, :, :keep].clone()

    def nbytes(self, payload: Tensor) -> int:
        return payload.untyped_storage().nbytes()


class RadixSlotEngine(SlotEngine):
    """Day 87 slots in one tensor, a suffix prefill and the copies of a hit."""

    def __init__(
        self, model: DecoderLanguageModel, *, slots: int, slot_tokens: int
    ) -> None:
        super().__init__(model, slots=slots, slot_tokens=slot_tokens)
        config = model.config
        self.layers = config.layer_count
        self.cache = torch.zeros(
            (
                config.layer_count,
                2,
                slots,
                config.head_count,
                slot_tokens,
                config.head_dim,
            ),
            dtype=model.token_embedding.weight.dtype,
            device=self.device,
        )
        self.keys = tuple(self.cache[layer, 0] for layer in range(self.layers))
        self.values = tuple(self.cache[layer, 1] for layer in range(self.layers))

    @property
    def kv_bytes_per_token(self) -> int:
        """Key and value bytes of one token in every layer."""

        return 2 * self.layers * self.width * self.cache.element_size()

    def load(self, slot: int, start: int, payload: Tensor) -> None:
        """Copy cached KV into ``slot`` at token ``start`` and on."""

        stop = start + payload.shape[3]
        if not 0 <= start < stop <= self.slot_tokens:
            raise RadixServeError("a cached prefix must fit its slot")
        with torch.inference_mode():
            self.cache[:, :, slot, :, start:stop] = payload

    def export(self, slot: int, start: int, stop: int) -> Tensor:
        """Copy the KV of tokens ``start`` to ``stop`` of ``slot`` for the tree."""

        if not 0 <= start < stop <= self.slot_tokens:
            raise RadixServeError("an exported run must lie inside its slot")
        with torch.inference_mode():
            return self.cache[:, :, slot, :, start:stop].clone()

    @torch.inference_mode()
    def prefill_from(
        self,
        slots: Sequence[int],
        prompts: Sequence[Sequence[int]],
        starts: Sequence[int],
    ) -> Tensor:
        """Prefill each prompt from its start; return the first output tokens."""

        count = len(slots)
        if (
            count == 0
            or count != len(prompts)
            or count != len(starts)
            or len(set(slots)) != count
        ):
            raise RadixServeError("a prefill needs one distinct slot for each prompt")
        lengths = [len(prompt) - start for prompt, start in zip(prompts, starts)]
        span = max(len(prompt) for prompt in prompts)
        if min(lengths) < 1 or min(starts) < 0 or span >= self.slot_tokens:
            raise RadixServeError(
                "each prompt must leave a suffix and room in its slot"
            )
        model = self.model
        longest = max(lengths)
        total = sum(lengths)
        # One host tensor carries every index, so one copy moves them.
        host = torch.zeros(
            2 * count * longest + 4 * total + 2 * count, dtype=torch.long
        )
        grid = host[: 2 * count * longest].view(2, count, longest)
        flat = host[2 * count * longest : 2 * count * longest + 4 * total].view(
            4, total
        )
        tail = host[2 * count * longest + 4 * total :]
        at = 0
        for row, (slot, prompt, start) in enumerate(zip(slots, prompts, starts)):
            size = len(prompt) - start
            grid[0, row, :size] = torch.tensor(prompt[start:], dtype=torch.long)
            grid[1, row, :size] = torch.arange(start, start + size)
            flat[0, at : at + size] = row
            flat[1, at : at + size] = torch.arange(size)
            flat[2, at : at + size] = slot
            flat[3, at : at + size] = grid[1, row, :size]
            tail[row] = slot
            tail[count + row] = size - 1
            at += size
        moved = host.to(self.device)
        tokens, positions = moved[: 2 * count * longest].view(2, count, longest)
        rows, columns, slot_rows, slot_positions = moved[
            2 * count * longest : 2 * count * longest + 4 * total
        ].view(4, total)
        where = moved[2 * count * longest + 4 * total :][:count]
        last = moved[2 * count * longest + 4 * total :][count:]
        hidden = model.token_embedding(tokens) + model.position_embedding(positions)
        keys_index = torch.arange(span, device=self.device)
        # A pad sees key 0 only, so its row stays finite; nothing reads it.
        allowed = (keys_index[None, None, :] <= positions[:, :, None])[:, None]
        shape = (count, longest, self.heads, self.head_dim)
        for layer, block in enumerate(model.blocks):
            attention = block.attention
            projected = attention.query_key_value(block.attention_norm(hidden))
            query, key, value = (
                part.view(shape) for part in projected.chunk(3, dim=-1)
            )
            self.keys[layer][slot_rows, :, slot_positions] = key[rows, columns]
            self.values[layer][slot_rows, :, slot_positions] = value[rows, columns]
            keys = self.keys[layer][where, :, :span]
            values = self.values[layer][where, :, :span]
            scores = query.transpose(1, 2) @ keys.transpose(-2, -1) * self.scale
            weights = F.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
            attended = (weights @ values).transpose(1, 2).contiguous()
            hidden = hidden + attention.projection(
                attended.view(count, longest, self.width)
            )
            hidden = hidden + block.feed_forward(block.feed_forward_norm(hidden))
        final = hidden[torch.arange(count, device=self.device), last]
        return model.lm_head(model.final_norm(final)).argmax(dim=-1)


@dataclass(frozen=True)
class PassRun:
    """What one pass did: its tick times, its tokens and its tree counts."""

    tick_ns: tuple[int, ...]
    outputs: tuple[tuple[int, ...], ...]
    admitted: tuple[tuple[int, ...], ...]
    hit_tokens: tuple[int, ...]
    tick_cached_tokens: tuple[int, ...]
    evicted_tokens: int
    tree_bytes: tuple[int, ...]
    device_bytes: tuple[int, ...]


def _device_bytes(device: torch.device) -> int | None:
    if device.type == "mps":
        return int(torch.mps.current_allocated_memory())
    return None


def run_pass(
    engine: RadixSlotEngine,
    workload: BuiltWorkload,
    mode: str,
    capacity_tokens: int,
    *,
    clock: Callable[[], int] = time.perf_counter_ns,
    memory: bool = False,
) -> PassRun:
    """Serve one workload once and time each tick on ``clock``.

    With ``memory=True`` the pass also reads, after each tick, the bytes of
    every tree tensor and, on MPS, the bytes that the MPS allocator holds.
    The clock restarts after these reads, but only a pass that nobody times
    reads memory. The pass clears its tree when it ends.
    """

    if not isinstance(engine, RadixSlotEngine) or not isinstance(
        workload, BuiltWorkload
    ):
        raise TypeError("run_pass needs a RadixSlotEngine and a BuiltWorkload")
    requests = workload.requests
    tree = new_tree(mode, capacity_tokens, TensorPayloads())
    loop = ClosedLoop(requests, engine.slots, mode, tree)
    slots = engine.slots
    device = engine.device
    outputs: list[list[int]] = [[] for _ in requests]
    durations: list[int] = []
    tree_bytes: list[int] = []
    device_bytes: list[int] = []
    with torch.inference_mode():
        last = torch.zeros(slots, dtype=torch.long, device=device)
        positions = [0] * slots
        if memory:
            start_bytes = _device_bytes(device)
            if start_bytes is not None:
                device_bytes.append(start_bytes)
        previous = clock()
        while not loop.done:
            decoded, admissions = loop.begin()
            if decoded:
                running = torch.zeros(slots, dtype=torch.bool)
                for index in decoded:
                    running[loop.slots[index]] = True
                following = engine.decode(last, positions)
                last = torch.where(running.to(device), following, last)
                for index in decoded:
                    positions[loop.slots[index]] += 1
            if admissions:
                for admission in admissions:
                    for start, payload in admission.segments:
                        engine.load(admission.slot, start, payload)
                where = [admission.slot for admission in admissions]
                prompts = [requests[item.request].prompt for item in admissions]
                first = engine.prefill_from(
                    where, prompts, [item.hit_tokens for item in admissions]
                )
                last[torch.tensor(where, dtype=torch.long).to(device)] = first
                for slot, prompt in zip(where, prompts):
                    positions[slot] = len(prompt)
            completed = loop.end(outputs, engine.export)
            values = last.tolist()
            now = clock()
            durations.append(now - previous)
            previous = now
            for index in (*decoded, *(item.request for item in admissions)):
                outputs[index].append(values[loop.slots[index]])
            for index in completed:
                positions[loop.slots[index]] = 0
            if memory:
                tree_bytes.append(0 if tree is None else tree.storage_bytes())
                reading = _device_bytes(device)
                if reading is not None:
                    device_bytes.append(reading)
                previous = clock()
    evicted = 0
    if tree is not None:
        tree.check()
        evicted = tree.evicted_tokens
        tree.clear()
    return PassRun(
        tick_ns=tuple(durations),
        outputs=tuple(tuple(output) for output in outputs),
        admitted=tuple(tick.admitted for tick in loop.ticks),
        hit_tokens=tuple(loop.hits),
        tick_cached_tokens=tuple(loop.cached_tokens),
        evicted_tokens=evicted,
        tree_bytes=tuple(tree_bytes),
        device_bytes=tuple(device_bytes),
    )
