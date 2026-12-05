"""Time P1 at three block sizes, C1 and the PyTorch call in one rotated run.

Each point draws one dense batch of seeded sequences, places its blocks in
a shuffled pool for each block size from the placement stream, and binds
the five sides to the device rows in plan order: P1 at 8, 16 and 32 tokens,
C1, then ``torch.nn.functional.scaled_dot_product_attention`` over the
same contiguous cache as C1. The timing is the Day 74 and Day 76 method,
run by the Day 78 sweep timer ``time_shapes``:

1. Each side runs ``warmup`` untimed samples.
2. Each timed sample calls ``synchronize``, reads ``perf_counter_ns``,
   launches ``calls_per_sample`` back-to-back calls, calls ``synchronize``
   again and reads the clock again.
3. Repeat r starts with side r mod 5 and runs each of the five sides once
   in order, so the order shifts by one side at every repeat.

A sample holds the fewest whole calls whose compulsory bytes reach
``target_bytes_per_sample``. Every side runs the same batch, so a ratio of
median rates is the inverse ratio of median sample times. After the last
sample, the latest output of each kernel must be within its declared bound
of the float64 reference at the checked rows, and the output of PyTorch
within its sanity bound, or the run stops.

The effective KV bandwidth of a side is its compulsory bytes over its
median time. Each point also records a traffic model, which is not a
measurement. Only the host timer ``time.perf_counter_ns`` makes a
measurement; any other clock is named ``injected``. These are
host-specific Apple GPU (Metal) timings; nothing here measures CUDA,
NVIDIA hardware, vLLM or serving throughput.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy

from .kernel_metal_benchmark import DeviceTiming, RunBudget, calls_per_sample
from .memory_access_benchmark import timer_name
from .metal_flash_reference import float64_digest
from .metal_fused_benchmark import side_rates
from .metal_launch_sweep_benchmark import time_shapes
from .metal_paged_config import PagedPoint, compulsory_bytes
from .metal_paged_correctness import compare
from .metal_paged_plan import (
    C1_SIDE,
    KERNEL_SIDES,
    PAGED_SIDES,
    SIDES,
    TORCH_SDPA,
    side_block,
)
from .metal_paged_reference import (
    BENCHMARK_STREAM,
    DecodeLayout,
    decode_inputs,
    decode_reference,
    place_blocks,
)
from .metal_paged_runtime import launch_mapping
from .metal_paged_source import HEADS, UINT32_BYTES, MetalPagedError

TRAFFIC_MODEL = {
    "p1": (
        "the compulsory bytes plus the table: each group reads the 4-byte table "
        "entry of every block of its sequence, and its length and table start"
    ),
    C1_SIDE: "the compulsory bytes plus each group's base and length, 8 bytes",
    TORCH_SDPA: "no model, because PyTorch does not name its kernel",
}


def modeled_bytes(side: str, layout: DecodeLayout) -> int | None:
    """Return the traffic model's device bytes for one call of one side."""

    compulsory = compulsory_bytes(layout)
    if side in PAGED_SIDES:
        blocks = sum(layout.blocks(side_block(side)))
        return compulsory + UINT32_BYTES * (HEADS * blocks + 2 * layout.groups)
    if side == C1_SIDE:
        return compulsory + 2 * UINT32_BYTES * layout.groups
    if side == TORCH_SDPA:
        return None
    raise MetalPagedError(f"{side!r} is not a timed side")


@dataclass(frozen=True)
class SideCheck:
    """How one side's latest output compares with the float64 reference."""

    max_abs_error: float
    max_bound_ratio: float
    differing_from_rounded_reference: int

    def to_mapping(self) -> dict[str, object]:
        """Return the check as a report records it."""

        return {
            "max_abs_error": self.max_abs_error,
            "max_bound_ratio": self.max_bound_ratio,
            "differing_from_rounded_reference": self.differing_from_rounded_reference,
        }


def check_outputs(
    outputs: Mapping[str, object], reference, layout: DecodeLayout, label: str
) -> dict[str, SideCheck]:
    """Compare each side's latest output at the checked rows, or stop the run."""

    size = layout.groups * layout.head_dim
    checks = {}
    for side in SIDES:
        output = outputs.get(side)
        if (
            not isinstance(output, numpy.ndarray)
            or output.dtype != numpy.float32
            or output.shape != (size,)
        ):
            raise MetalPagedError(f"{label}: {side} returned no flat float32 output")
        bound = reference.vendor_bound if side == TORCH_SDPA else reference.bound
        error, ratio, differing = compare(
            output, reference, bound, layout.head_dim, f"{label} {side}"
        )
        checks[side] = SideCheck(float(error.max()), ratio, differing)
    return checks


def point_placements(seed: int, index: int, layout: DecodeLayout) -> dict:
    """The shuffled pool of each block size for one point, with no free blocks."""

    return {
        side_block(side): place_blocks(
            seed, BENCHMARK_STREAM, index, layout, side_block(side), 0
        )
        for side in PAGED_SIDES
    }


@dataclass(frozen=True)
class TimedPoint:
    """One timing point: five sides timed on the same logical rows."""

    point: PagedPoint
    check_groups: int
    digests: dict[str, str]
    placements: dict[str, dict[str, object]]
    reference_sha256: str
    timings: tuple[DeviceTiming, ...]
    checks: Mapping[str, SideCheck]

    def to_mapping(self) -> dict[str, object]:
        """Return the point with raw samples, rates, models and checks."""

        layout = self.point.shape.layout()
        compulsory = compulsory_bytes(layout)
        return {
            **self.point.to_mapping(),
            "layout": layout.to_mapping(),
            "launches": {side: launch_mapping(side, layout) for side in KERNEL_SIDES},
            **self.digests,
            "placements": self.placements,
            "check_groups": self.check_groups,
            "reference_sha256": self.reference_sha256,
            "compulsory_bytes_per_call": compulsory,
            "side_order": [timing.implementation for timing in self.timings],
            "sides": {
                timing.implementation: side_rates(
                    timing, compulsory, modeled_bytes(timing.implementation, layout)
                )
                for timing in self.timings
            },
            "checks": {name: check.to_mapping() for name, check in self.checks.items()},
        }


def benchmark_point(
    backend: object,
    *,
    seed: int,
    point: PagedPoint,
    inputs: str,
    check_groups: int,
    warmup: int,
    repeats: int,
    target_bytes_per_sample: int,
    clock: Callable[[], int] = time.perf_counter_ns,
    budget: RunBudget | None = None,
) -> TimedPoint:
    """Bind the five sides of one point to the device and time them in rotation."""

    if not isinstance(point, PagedPoint):
        raise TypeError("a timing point must be a PagedPoint")
    layout = point.shape.layout()
    values = decode_inputs(seed, BENCHMARK_STREAM, point.index, layout, inputs)
    placements = point_placements(seed, point.index, layout)
    reference = decode_reference(values, check_groups)
    workload = backend.workload(values, placements)
    if tuple(workload.sides) != SIDES:
        raise MetalPagedError("a workload must bind the five sides in plan order")
    calls = calls_per_sample(compulsory_bytes(layout), target_bytes_per_sample)
    samples = time_shapes(
        workload,
        calls_per_sample=calls,
        warmup=warmup,
        repeats=repeats,
        clock=clock,
        budget=budget,
    )
    shape = point.shape
    label = f"point {point.index} ({shape.batch} x {shape.context} d{shape.head_dim})"
    checks = check_outputs(workload.outputs(), reference, layout, label)
    del workload
    timer = timer_name(clock)
    return TimedPoint(
        point=point,
        check_groups=check_groups,
        digests=values.digests(),
        placements={
            str(block): placement.to_mapping()
            for block, placement in placements.items()
        },
        reference_sha256=float64_digest(reference.output),
        timings=tuple(
            DeviceTiming(name, calls, warmup, repeats, series, timer)
            for name, series in zip(SIDES, samples)
        ),
        checks=checks,
    )
