"""A NumPy float32 stand-in for the Day 86 runtime, for the CPU tests.

The stand-in has the methods of ``MetalPagedRuntime``. It builds the same
pools, tables and contiguous caches as the runtime and reads K and V
through them, so a layout or table fault shows on the CPU too. It is not
the GPU and makes no measurement, so every report that it helps to make
verifies only as synthetic timing.
"""

import numpy
import pytest

from ai_journey.kernel_metal_geometry import PipelineLimits
from ai_journey.metal_paged_plan import (
    C1_SIDE,
    KERNEL_SIDES,
    PAGED_SIDES,
    SIDES,
    side_block,
)
from ai_journey.metal_paged_reference import (
    CORRECTNESS_STREAM,
    OUTPUT_GUARD,
    DecodeLayout,
    contiguous_cache,
    decode_inputs,
    decode_reference,
    gather_groups,
    paged_pool,
    place_blocks,
    sentinel_output,
)
from ai_journey.metal_paged_runtime import PagedWorkload, require_placements
from ai_journey.metal_paged_source import (
    HEADS,
    KERNELS,
    MetalPagedError,
    paged_library,
    scale,
)
from ai_journey.metal_fused_reference import exp64


def gather_paged(inputs, placement, tables=None):
    """Read each sequence's K and V rows back through its block table.

    ``tables`` replaces the table that the reads follow, not the pool.
    """

    layout, block = inputs.layout, placement.block
    tables = placement.tables if tables is None else tables
    d = layout.head_dim
    pools = [
        pool.reshape(placement.pool_blocks, HEADS, block, d)
        for pool in paged_pool(inputs, placement)
    ]
    starts = layout.table_starts(block)
    rows = []
    for index, length in enumerate(layout.lengths):
        count = -(-length // block)
        ids = tables[starts[index] : starts[index] + count].astype(int)
        rows.append(
            [
                pool[ids].transpose(1, 0, 2, 3).reshape(HEADS, -1, d)[:, :length]
                for pool in pools
            ]
        )
    return rows


def gather_contiguous(inputs, stride):
    """Read each sequence's K and V rows back from its runs of the cache."""

    layout = inputs.layout
    d = layout.head_dim
    caches = [cache.reshape(-1, d) for cache in contiguous_cache(inputs, stride)]
    bases = layout.bases(stride)
    rows = []
    for index, length in enumerate(layout.lengths):
        heads = [
            [cache[int(bases[index * HEADS + h]) :][:length] for h in range(HEADS)]
            for cache in caches
        ]
        rows.append([numpy.stack(part) for part in heads])
    return rows


def float32_decode(inputs, rows):
    """Plain float32 decode over the gathered rows: one O row per sequence and head."""

    layout = inputs.layout
    d = layout.head_dim
    out = []
    for index, (k, v) in enumerate(rows):
        q = inputs.q.reshape(-1, d)[index * HEADS : (index + 1) * HEADS]
        scores = numpy.einsum("hd,hld->hl", q, k).astype(numpy.float32)
        scores = scores * numpy.float32(scale(d))
        weights = numpy.exp(scores - scores.max(axis=1, keepdims=True))
        weights = weights / weights.sum(axis=1, keepdims=True)
        out.append(numpy.einsum("hl,hld->hd", weights, v).astype(numpy.float32))
    return numpy.concatenate(out).reshape(-1)


def side_output(inputs, side, placements=None, stride=None):
    if side in PAGED_SIDES:
        return float32_decode(
            inputs, gather_paged(inputs, placements[side_block(side)])
        )
    if side == C1_SIDE:
        return float32_decode(inputs, gather_contiguous(inputs, stride))
    return float32_decode(inputs, gather_contiguous(inputs, inputs.layout.longest))


def readings(current=1 << 20, driver=1 << 21):
    counters = {"current_bytes": current, "driver_bytes": driver}
    return {
        "before": dict(counters),
        "after_allocation": dict(counters),
        "after_call": dict(counters),
        "peak_during_call": dict(counters),
        "polls": 3,
    }


class PagedEmulator:
    """The runtime's interface over float32 NumPy, with chosen pipeline limits."""

    backend = "injected"

    def __init__(self, limits=None, corrupt=None, memory=None):
        self.library_source = paged_library()
        self.torch_version = "2.15.0"
        self.mps_switches = {
            "PYTORCH_MPS_FAST_MATH": None,
            "PYTORCH_MPS_PREFER_METAL": None,
        }
        self.limits = {
            name: PipelineLimits(1024, 32, kernel.threadgroup_bytes)
            for name, kernel in KERNELS.items()
        }
        self.limits.update(limits or {})
        self.corrupt = corrupt or (lambda side, output: output)
        self.memory_readings = memory or (lambda side: readings())
        self.synchronized = 0

    def synchronize(self):
        self.synchronized += 1

    def run(self, inputs, side, *, placement=None, stride=None, guard=OUTPUT_GUARD):
        output = sentinel_output(inputs.layout, guard)
        values = side_output(
            inputs, side, {side_block(side): placement} if placement else None, stride
        )
        output[: values.size] = values
        return self.corrupt(side, output)

    def exp_probe(self, arguments):
        return exp64(arguments.astype(numpy.float64)).astype(numpy.float32)

    def memory(self, inputs, placements):
        require_placements(inputs.layout, placements)
        outputs = {
            side: self.corrupt(
                side, side_output(inputs, side, placements, inputs.layout.longest)
            )
            for side in SIDES
        }
        return {side: self.memory_readings(side) for side in SIDES}, outputs

    def workload(self, inputs, placements):
        layout = inputs.layout
        if not layout.dense:
            raise MetalPagedError("a timing point holds sequences of one length")
        require_placements(layout, placements)
        results = {
            side: side_output(inputs, side, placements, layout.longest)
            for side in SIDES
        }
        calls = {side: (lambda: None) for side in SIDES}

        def outputs():
            return {side: self.corrupt(side, results[side].copy()) for side in SIDES}

        return PagedWorkload(sides=calls, synchronize=self.synchronize, outputs=outputs)


def stand_in_placements(layout, free=0, stream=CORRECTNESS_STREAM, index=0):
    return {
        side_block(side): place_blocks(
            86, stream, index, layout, side_block(side), free
        )
        for side in PAGED_SIDES
    }


@pytest.mark.parametrize("side", KERNEL_SIDES)
def test_the_stand_in_reads_through_the_layouts_and_meets_the_bound(side):
    layout = DecodeLayout((1, 7, 33, 300), 128)
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 0, layout, "wide_scores")
    reference = decode_reference(inputs)
    chosen = stand_in_placements(layout, free=4)
    cache = (
        {"placement": chosen[side_block(side)]}
        if side in PAGED_SIDES
        else {"stride": layout.longest + 3}
    )

    output = PagedEmulator().run(inputs, side, **cache)
    rows = gather_groups(output, reference.groups, 128)
    assert numpy.max(numpy.abs(rows - reference.output) / reference.bound) <= 1.0


def test_a_wrong_table_entry_reads_a_sentinel_and_gives_nan_on_the_cpu_too():
    layout = DecodeLayout((5, 40), 64)
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 0, layout, "normal")
    placement = place_blocks(86, CORRECTNESS_STREAM, 0, layout, 8, 2)
    tables = placement.tables.copy()
    tables[-1] = placement.free_ids()[0]

    rows = float32_decode(inputs, gather_paged(inputs, placement, tables))
    rows = rows.reshape(-1, 64)
    assert numpy.all(numpy.isnan(rows[HEADS:])) and numpy.all(
        numpy.isfinite(rows[:HEADS])
    )
