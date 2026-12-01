"""The KV memory of each side for a seeded mix of lengths, measured and by design.

The memory mix draws ``sequences`` context lengths uniform from 1 to
``max_length`` and their inputs from the memory stream. The runtime runs
each side alone after ``torch.mps.empty_cache()`` and reads the two MPS
counters before the side allocates, after it allocates and after the
call. The fourth reading, ``peak_during_call``, is the largest value of
the polls of a second thread, from just before the call until the call
ends, and of one more reading after the call ends. The poll count
includes that last reading. This module checks those readings for form,
derives three differences from them, checks each side's output against
the float64 reference, and sets beside them the bytes that each side
allocates by its construction:

- P1 at block size B: a pool of exactly the blocks of the mix, ``sum_s
  ceil(L_s / B)`` blocks of ``2 * 8 * B * D * 4`` bytes, with the table,
  the table starts and the lengths.
- C1: one run of ``max_s L_s`` rows for each sequence and head, the
  contiguous cache padded to the longest length, with the bases and the
  lengths.
- The PyTorch call: the same padded cache with zero pads, and a boolean
  mask of ``B x 1 x 1 x L`` bytes, because the mix is ragged.

Each side also allocates its query rows. A kernel side allocates its output
before its call, but the PyTorch call allocates its own output. So the
growth after allocation of the PyTorch side does not include its output,
and the output shows in its peak and in its reading after the call.
``COUNTERS_MEASURE`` and ``COUNTERS_CANNOT_SHOW`` state what the readings
mean and where they stop.
"""

from __future__ import annotations

from collections.abc import Mapping

from .metal_flash_reference import float64_digest
from .metal_paged_correctness import compare
from .metal_paged_plan import C1_SIDE, PAGED_SIDES, SIDES, TORCH_SDPA, side_block
from .metal_paged_reference import (
    MEMORY_STREAM,
    DecodeLayout,
    DecodeReference,
    Placement,
    decode_inputs,
    decode_reference,
    mixed_lengths,
    place_blocks,
)
from .metal_paged_runtime import COUNTERS, READINGS
from .metal_paged_source import FLOAT32_BYTES, HEADS, UINT32_BYTES, MetalPagedError

MAX_BYTES = 1 << 40
MAX_POLLS = 1 << 40
COUNTERS_MEASURE = (
    "torch.mps.current_allocated_memory() is the bytes of live tensors in the "
    "PyTorch MPS allocator, rounded up to its blocks; "
    "torch.mps.driver_allocated_memory() is the bytes that the Metal driver "
    "holds for this process, with the allocator cache and the buffers of the "
    "MPS frameworks; each side runs alone after torch.mps.empty_cache(), and a "
    "second thread polls both counters from just before its call until the call "
    "ends; peak_during_call is the largest value of those polls and of one more "
    "reading after the call ends, and polls counts that reading too; a kernel "
    "side allocates its output before its call, but the PyTorch call allocates "
    "its own output, so allocated_current_bytes of the PyTorch side does not "
    "include that output"
)
COUNTERS_CANNOT_SHOW = (
    "which allocated bytes hold a token: pad rows and the unused slots of a last "
    "block count as allocated; whether the system backs each page of an "
    "allocation with physical memory; a buffer that lives and dies between two "
    "polls; threadgroup memory, registers and other on-chip storage; memory that "
    "Metal or the operating system holds outside these two counters; which "
    "kernel PyTorch ran; the driver counter grows in large heaps, so it is "
    "coarse; and a serving system that allocates one pool for all requests in "
    "advance, which this lab does not model"
)
CONSTRUCTION = {
    "p1": (
        "a pool of exactly the blocks of the mix, sum_s ceil(L_s / B) blocks of 2 "
        "* 8 * B * D * 4 bytes for K and V; the table, 4 bytes for each block; the "
        "table starts and the lengths, 8 bytes for each sequence; the query rows "
        "and the output, 2 * 8 * D * 4 bytes for each sequence"
    ),
    C1_SIDE: (
        "K and V padded to the longest length, 2 * 8 * max_s L_s * D * 4 bytes for "
        "each sequence; the bases, 4 bytes for each sequence and head; the lengths, "
        "4 bytes for each sequence; the query rows and the output"
    ),
    TORCH_SDPA: (
        "K and V padded with zeros to the longest length, as for C1; a boolean mask "
        "of max_s L_s bytes for each sequence; the query rows, and the output that "
        "the call returns; any scratch of the call is not known by construction"
    ),
}


def construction_bytes(
    side: str, layout: DecodeLayout, placements: Mapping[int, Placement]
) -> dict[str, int]:
    """Return the bytes that one side allocates by its design, by kind."""

    if not isinstance(layout, DecodeLayout):
        raise TypeError("layout must be a DecodeLayout")
    d, sequences, groups = layout.head_dim, layout.sequences, layout.groups
    rows = 2 * FLOAT32_BYTES * groups * d
    padded = 2 * FLOAT32_BYTES * HEADS * sequences * layout.longest * d
    if side in PAGED_SIDES:
        placement = placements[side_block(side)]
        pool = 2 * FLOAT32_BYTES * placement.pool_blocks * HEADS * placement.block * d
        index = UINT32_BYTES * (placement.used + 2 * sequences)
        return {"kv": pool, "index": index, "query_output": rows}
    if side == C1_SIDE:
        index = UINT32_BYTES * (groups + sequences)
        return {"kv": padded, "index": index, "query_output": rows}
    if side == TORCH_SDPA:
        return {"kv": padded, "index": sequences * layout.longest, "query_output": rows}
    raise MetalPagedError(f"{side!r} is not a timed side")


def token_slots(layout: DecodeLayout) -> dict[str, object]:
    """The token slots that each layout allocates, and the share that holds a token."""

    padded = layout.sequences * layout.longest
    paged = {
        str(block): {
            **layout.paged_tokens(block),
            "token_share": layout.tokens
            / layout.paged_tokens(block)["allocated_tokens"],
        }
        for block in (side_block(side) for side in PAGED_SIDES)
    }
    return {
        "tokens": layout.tokens,
        "paged": paged,
        "contiguous": {
            "allocated_tokens": padded,
            "pad_tokens": padded - layout.tokens,
            "token_share": layout.tokens / padded,
        },
    }


def _counters(value: object, label: str) -> dict[str, int]:
    if (
        type(value) is not dict
        or set(value) != set(COUNTERS)
        or not all(
            type(value[name]) is int and 0 <= value[name] <= MAX_BYTES
            for name in COUNTERS
        )
    ):
        raise MetalPagedError(f"{label} must hold two byte counts")
    return dict(value)


def side_memory(
    side: str,
    layout: DecodeLayout,
    placements: Mapping[int, Placement],
    readings: Mapping[str, object],
) -> dict[str, object]:
    """Return one side's readings with the derived differences and its design."""

    if type(readings) is not dict or set(readings) != {*READINGS, "polls"}:
        raise MetalPagedError(f"the memory readings of {side} do not match the form")
    values = {name: _counters(readings[name], f"{side} {name}") for name in READINGS}
    polls = readings["polls"]
    if type(polls) is not int or not 1 <= polls <= MAX_POLLS:
        raise MetalPagedError(f"the poll count of {side} must be a positive integer")
    built = construction_bytes(side, layout, placements)
    return {
        "readings": {**values, "polls": polls},
        "construction": CONSTRUCTION["p1" if side in PAGED_SIDES else side],
        "construction_bytes": built,
        "known_construction_bytes": sum(built.values()),
        "allocated_current_bytes": values["after_allocation"]["current_bytes"]
        - values["before"]["current_bytes"],
        "peak_current_over_allocation_bytes": values["peak_during_call"][
            "current_bytes"
        ]
        - values["after_allocation"]["current_bytes"],
        "peak_driver_over_before_bytes": values["peak_during_call"]["driver_bytes"]
        - values["before"]["driver_bytes"],
    }


def mix_checks(
    outputs: object, reference: DecodeReference, layout: DecodeLayout
) -> dict[str, dict[str, object]]:
    """Check each side's output of the memory run, or stop the run.

    The kernel sides meet the declared bound and the PyTorch call meets the
    sanity bound, so the memory run computed the decode it measured.
    """

    if type(outputs) is not dict or set(outputs) != set(SIDES):
        raise MetalPagedError("memory outputs must cover the five sides")
    checks = {}
    for side in SIDES:
        output = outputs[side]
        size = layout.groups * layout.head_dim
        if getattr(output, "shape", None) != (size,) or output.dtype.name != "float32":
            raise MetalPagedError(f"the memory run of {side} returned no flat output")
        bound = reference.vendor_bound if side == TORCH_SDPA else reference.bound
        error, ratio, differing = compare(
            output, reference, bound, layout.head_dim, f"memory {side}"
        )
        checks[side] = {
            "max_abs_error": float(error.max()),
            "max_bound_ratio": ratio,
            "differing_from_rounded_reference": differing,
        }
    return checks


def mix_memory(
    layout: DecodeLayout,
    placements: Mapping[int, Placement],
    readings: object,
) -> dict[str, object]:
    """Return the memory record of every side of the mix, in plan order."""

    if type(readings) is not dict or set(readings) != set(SIDES):
        raise MetalPagedError("memory readings must cover the five sides")
    sides = {
        side: side_memory(side, layout, placements, readings[side]) for side in SIDES
    }
    contiguous = sides[C1_SIDE]["construction_bytes"]["kv"]
    return {
        "sides": sides,
        "kv_over_contiguous": {
            side: sides[side]["construction_bytes"]["kv"] / contiguous
            for side in PAGED_SIDES
        },
        "allocated_over_contiguous": {
            side: sides[side]["allocated_current_bytes"]
            / sides[C1_SIDE]["allocated_current_bytes"]
            for side in PAGED_SIDES
        }
        if sides[C1_SIDE]["allocated_current_bytes"] > 0
        else None,
    }


def mix_layout(seed: int, controls: object) -> DecodeLayout:
    """The ragged batch of the memory mix, from the memory stream."""

    lengths = mixed_lengths(seed, controls.sequences, controls.max_length)
    return DecodeLayout(lengths, controls.head_dim)


def mix_placements(seed: int, layout: DecodeLayout) -> dict[int, Placement]:
    """The pool of each block size for the mix: exactly its blocks, shuffled."""

    return {
        side_block(side): place_blocks(
            seed, MEMORY_STREAM, 0, layout, side_block(side), 0
        )
        for side in PAGED_SIDES
    }


def measure_mix(backend: object, *, seed: int, controls: object) -> dict[str, object]:
    """Measure the memory of each side for the mix and check each side's output."""

    layout = mix_layout(seed, controls)
    inputs = decode_inputs(seed, MEMORY_STREAM, 0, layout, controls.inputs)
    placements = mix_placements(seed, layout)
    reference = decode_reference(inputs)
    readings, outputs = backend.memory(inputs, placements)
    return {
        "lengths": list(layout.lengths),
        "layout": layout.to_mapping(),
        **inputs.digests(),
        "placements": {
            str(block): placement.to_mapping()
            for block, placement in placements.items()
        },
        "reference_sha256": float64_digest(reference.output),
        "tokens": token_slots(layout),
        **mix_memory(layout, placements, readings),
        "checks": mix_checks(outputs, reference, layout),
    }
