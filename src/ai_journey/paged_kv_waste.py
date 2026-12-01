"""KV memory waste of contiguous chunks and of paged blocks, with explicit rules.

A request has p prompt tokens and stores o output tokens. At decode point g,
0 <= g <= o, it holds n = p + g tokens and ends at f = p + o tokens. Section
3.1 of the paper names three kinds of waste. This model counts them so:

* Contiguous preallocation to the maximum length M, as Orca (Max) does in
  section 6.1: the request holds one chunk of M slots. ``used`` is n,
  ``reserved`` is f - n (slots that later tokens of the request fill) and
  ``internal`` is M - f (slots that no token of the request fills).
* Paging with block size B: the request holds ceil(n / B) blocks. Of the
  empty slots of its last block, ``reserved`` is the part that later tokens
  fill, min(empty, f - n), and ``internal`` is the rest.
* ``external`` is the tail of the budget that cannot hold one more unit, a
  chunk or a block. The paper blames a buddy allocator for the external
  fragmentation of real systems; every chunk here has the same size, so the
  tail is the only external waste that this model can show.

The lifetime average of a request weights its o + 1 decode points equally.
The batch of a scheme is the longest first-come-first-serve prefix of a
length set whose requests all fit at their final length, so no request of
the batch needs a preemption; ``inference_paging`` counts those blocks, and
a chunk of M slots is one block of M slots. The waste of a batch sums the
lifetime averages of its requests, and ``free`` is the rest of the budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .inference_paging import admit_paged_allocation, plan_paged_allocation
from .matmul_model_traffic import ratio_mapping
from .paged_kv_blocks import PagedKVError, blocks_for, require_int
from .paged_kv_config import GIB, KIB, PagedKVConfig
from .paged_kv_workload import LengthSet, RequestShape, length_sets

CONTIGUOUS = "contiguous"
PAGED = "paged"
KINDS = (CONTIGUOUS, PAGED)
MEMORY = "memory"
REQUESTS = "requests"
SHARES = ("used", "reserved", "internal", "external", "free")
# Figure 3: request A (7-token prompt, chunk of 2048) and B (3 tokens, 512),
# each one decode step after its prompt.
FIGURE_3 = (
    ("A", 7, 3, 1, 2048),
    ("B", 3, 2, 1, 512),
)


@dataclass(frozen=True)
class SlotCounts:
    """The slots that one request holds at one decode point, by kind."""

    used: int
    reserved: int
    internal: int

    @property
    def allocated(self) -> int:
        return self.used + self.reserved + self.internal

    def to_mapping(self) -> dict[str, int]:
        return {
            "used": self.used,
            "reserved": self.reserved,
            "internal": self.internal,
            "allocated": self.allocated,
        }


def _point(prompt: int, output: int, generated: int) -> tuple[int, int]:
    require_int(prompt, "prompt", 1, 1 << 20)
    require_int(output, "output", 1, 1 << 20)
    require_int(generated, "generated", 0, output)
    return prompt + generated, prompt + output


def contiguous_point(
    prompt: int, output: int, generated: int, maximum: int
) -> SlotCounts:
    """Count the slots of one chunk of ``maximum`` slots at one decode point."""

    stored, final = _point(prompt, output, generated)
    require_int(maximum, "maximum", final, 1 << 20)
    return SlotCounts(stored, final - stored, maximum - final)


def paged_point(
    prompt: int, output: int, generated: int, block_size: int
) -> SlotCounts:
    """Count the slots of ceil(n / B) blocks at one decode point."""

    stored, final = _point(prompt, output, generated)
    require_int(block_size, "block_size", 1, 1 << 20)
    empty = blocks_for(stored, block_size) * block_size - stored
    reserved = min(empty, final - stored)
    return SlotCounts(stored, reserved, empty - reserved)


@dataclass(frozen=True)
class Scheme:
    """Contiguous chunks of ``unit_tokens`` slots, or blocks of that many slots."""

    kind: str
    unit_tokens: int

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise PagedKVError(f"scheme kind must be one of {KINDS}")
        require_int(self.unit_tokens, "unit_tokens", 1, 1 << 20)

    @property
    def key(self) -> str:
        return f"{self.kind}-{self.unit_tokens}"

    def point(self, shape: RequestShape, generated: int) -> SlotCounts:
        if self.kind == CONTIGUOUS:
            return contiguous_point(
                shape.prompt_tokens, shape.output_tokens, generated, self.unit_tokens
            )
        return paged_point(
            shape.prompt_tokens, shape.output_tokens, generated, self.unit_tokens
        )

    def lifetime(self, shape: RequestShape) -> tuple[Fraction, Fraction, Fraction]:
        """Average (used, reserved, internal) slots over the o + 1 decode points."""

        points = [self.point(shape, g) for g in range(shape.output_tokens + 1)]
        count = len(points)
        return (
            Fraction(sum(item.used for item in points), count),
            Fraction(sum(item.reserved for item in points), count),
            Fraction(sum(item.internal for item in points), count),
        )


def schemes(config: PagedKVConfig) -> tuple[Scheme, ...]:
    """Return the contiguous scheme and one paged scheme for each block size."""

    if type(config) is not PagedKVConfig:
        raise TypeError("config must be PagedKVConfig")
    contiguous = Scheme(CONTIGUOUS, config.model.max_sequence_tokens)
    return (contiguous, *(Scheme(PAGED, size) for size in config.block_sizes))


@dataclass(frozen=True)
class Capacity:
    """The units of a budget, its tail, and the batch that fits at final length."""

    scheme: Scheme
    unit_bytes: int
    units: int
    external_bytes: int
    batch: int
    limited_by: str
    final_allocated_bytes: int
    final_internal_tokens: int


def capacity(
    lengths: LengthSet, scheme: Scheme, budget_bytes: int, bytes_per_token: int
) -> Capacity:
    """Return the longest FCFS prefix of ``lengths`` that fits at its final length."""

    require_int(budget_bytes, "budget_bytes", 1, 1 << 50)
    require_int(bytes_per_token, "bytes_per_token", 1, 1 << 30)
    unit_bytes = scheme.unit_tokens * bytes_per_token
    units = budget_bytes // unit_bytes
    finals = tuple(shape.final_tokens for shape in lengths.shapes)
    if scheme.kind == CONTIGUOUS and max(finals) > scheme.unit_tokens:
        raise PagedKVError(
            f"a request of {lengths.key} exceeds the chunk of {scheme.key}"
        )
    used = batch = 0
    for final in finals:
        need = blocks_for(final, scheme.unit_tokens)
        if used + need > units:
            break
        used += need
        batch += 1
    if batch == 0:
        raise PagedKVError(f"no request of {lengths.key} fits {scheme.key}")

    def plan(count: int):
        return plan_paged_allocation(
            finals[:count],
            block_tokens=scheme.unit_tokens,
            bytes_per_token=bytes_per_token,
        )

    allocation = plan(batch)
    # The Day 61 paging helpers must agree: the batch fits, one more does not.
    if not admit_paged_allocation(allocation, capacity_bytes=budget_bytes).admitted:
        raise PagedKVError("the batch does not fit the budget")
    if (
        batch < len(finals)
        and admit_paged_allocation(
            plan(batch + 1), capacity_bytes=budget_bytes
        ).admitted
    ):
        raise PagedKVError("a longer batch fits the budget")
    return Capacity(
        scheme=scheme,
        unit_bytes=unit_bytes,
        units=units,
        external_bytes=budget_bytes - units * unit_bytes,
        batch=batch,
        limited_by=MEMORY if batch < len(finals) else REQUESTS,
        final_allocated_bytes=allocation.allocated_bytes,
        final_internal_tokens=allocation.internal_waste_tokens,
    )


def waste_row(
    lengths: LengthSet, scheme: Scheme, budget_bytes: int, bytes_per_token: int
) -> dict[str, object]:
    """Return the capacity and the lifetime-average waste of one batch."""

    fit = capacity(lengths, scheme, budget_bytes, bytes_per_token)
    used = reserved = internal = Fraction(0)
    for shape in lengths.shapes[: fit.batch]:
        average = scheme.lifetime(shape)
        used += average[0]
        reserved += average[1]
        internal += average[2]
    used, reserved, internal = (
        value * bytes_per_token for value in (used, reserved, internal)
    )
    external = Fraction(fit.external_bytes)
    free = budget_bytes - used - reserved - internal - external
    if free < 0:
        raise PagedKVError("the batch overflows its budget")
    values = {
        "used": used,
        "reserved": reserved,
        "internal": internal,
        "external": external,
        "free": free,
    }
    finals = [shape.final_tokens for shape in lengths.shapes[: fit.batch]]
    return {
        "set": lengths.key,
        "scheme": scheme.key,
        "kind": scheme.kind,
        "unit_tokens": scheme.unit_tokens,
        "unit_bytes": fit.unit_bytes,
        "units": fit.units,
        "batch": fit.batch,
        "limited_by": fit.limited_by,
        "final": {
            "allocated_bytes": fit.final_allocated_bytes,
            "used_bytes": sum(finals) * bytes_per_token,
            "internal_bytes": fit.final_internal_tokens * bytes_per_token,
        },
        "average_bytes": {name: ratio_mapping(value) for name, value in values.items()},
        "shares": {
            name: ratio_mapping(value / budget_bytes) for name, value in values.items()
        },
    }


def waste_table(config: PagedKVConfig) -> list[dict[str, object]]:
    """Return one row for each length set and each scheme of the config."""

    budget = config.kv_budget_bytes
    per_token = config.kv_bytes_per_token
    return [
        waste_row(lengths, scheme, budget, per_token)
        for lengths in length_sets(config)
        for scheme in schemes(config)
    ]


def derivation(config: PagedKVConfig) -> dict[str, object]:
    """Derive the KV bytes of a token, a request and the budget step by step."""

    model = config.model
    per_token = config.kv_bytes_per_token
    budget = config.kv_budget_bytes
    return {
        "model": model.name,
        "kv_bytes_per_token": {
            "keys_and_values": 2,
            "layers": model.layers,
            "attention_heads": model.attention_heads,
            "head_dim": model.head_dim,
            "hidden_size": model.hidden_size,
            "bytes_per_element": model.bytes_per_element,
            "bytes": per_token,
            "kib": ratio_mapping(Fraction(per_token, KIB)),
        },
        "max_request": {
            "tokens": model.max_sequence_tokens,
            "bytes": model.max_request_bytes,
            "gib": ratio_mapping(Fraction(model.max_request_bytes, GIB)),
        },
        "budget": {
            "gpu": config.server.gpu,
            "kv_cache_gib": config.server.gigabytes("kv_cache_gb"),
            "bytes": budget,
            "slots": config.kv_slots,
            "slot_tail_bytes": budget - config.kv_slots * per_token,
        },
        "units": [
            {
                "scheme": scheme.key,
                "unit_tokens": scheme.unit_tokens,
                "unit_bytes": scheme.unit_tokens * per_token,
                "units": budget // (scheme.unit_tokens * per_token),
                "external_bytes": budget % (scheme.unit_tokens * per_token),
            }
            for scheme in schemes(config)
        ],
    }


def figure_3() -> list[dict[str, object]]:
    """Count the two requests of Figure 3, each with its own chunk size."""

    return [
        {
            "request": name,
            "prompt_tokens": prompt,
            "output_tokens": output,
            "generated_tokens": generated,
            "chunk_tokens": maximum,
            **contiguous_point(prompt, output, generated, maximum).to_mapping(),
        }
        for name, prompt, output, generated, maximum in FIGURE_3
    ]
