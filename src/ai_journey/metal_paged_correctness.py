"""Correctness of P1 and C1 on seeded ragged cases, with determinism measured.

The run first measures the Day 79 exp probe: ``precise::exp`` must meet
the probe rule, or the run stops, because the bound assumes it. Each case
then draws a ragged batch, places its blocks in a shuffled pool with free
blocks for each block size, writes a contiguous cache with three pad rows
after the longest run, and computes the float64 reference of every row.
P1 at each block size and C1 run ``repeats`` times, each run into a fresh
O buffer of sentinels.

Every free block, every slot past the length in a last block and every pad
row holds the NaN sentinel, and so do the guard rows of O. Three rules
apply to the output of every repeat, and a case that breaks one stops the
run, so a report never holds a failed check:

- Every guard row of O keeps its sentinel bits.
- Every output value is finite. A sentinel in the K row of a token inside
  the length, or in a V row that the weighted sum reads, makes its row
  NaN. The runtime tests show this for a table entry that names a free
  block and for a V loop past ``count``. A K sentinel in a slot past the
  length does not show, because ``valid`` drops its score, so only
  ``require_guarded_reads`` shows that no kernel reads those K rows.
- Every value is within its declared bound of the float64 reference.

A race or a missed barrier can spoil one repeat only, so the rules check
each repeat. Two facts are measurements, not rules: ``identical_repeats``
records whether every repeat gave the bits of the first, and
``differing_from_rounded_reference`` counts the values whose bits differ
from the reference rounded to float32.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy

from .metal_flash_reference import float64_digest
from .metal_fused_correctness import check_exp_probe
from .metal_fused_reference import SENTINEL_BITS, float32_sha256
from .metal_fused_source import MetalFusedError
from .metal_paged_config import PagedCase
from .metal_paged_plan import KERNEL_SIDES, PAGED_SIDES, side_block
from .metal_paged_reference import (
    CONTIGUOUS_PAD,
    CORRECTNESS_STREAM,
    MAX_INDEX,
    OUTPUT_GUARD,
    DecodeLayout,
    DecodeReference,
    Placement,
    decode_inputs,
    decode_reference,
    gather_groups,
    place_blocks,
    unscaled_exp_overflows,
)
from .metal_paged_runtime import launch_mapping
from .metal_paged_source import HEADS, MetalPagedError, require_size

RULES = (
    "every guard row of O keeps its sentinel in every repeat; every output is "
    "finite; every value is within its bound of the reference; "
    "identical_repeats and differing_from_rounded_reference are measured"
)
SENTINELS = (
    "every free block, every slot past the length in a last block and every pad "
    "row of the contiguous cache holds the quiet-NaN sentinel 0x7fc00000"
)


def check_probe(backend: object) -> dict[str, object]:
    """Run the Day 79 exp probe once; stop when it breaks the bound's assumption."""

    try:
        return check_exp_probe(backend).to_mapping()
    except MetalPagedError:
        raise
    except MetalFusedError as error:
        raise MetalPagedError(str(error)) from error


def pool_sentinel_rows(layout: DecodeLayout, placement: Placement) -> int:
    """The K rows of a pool that hold the sentinel: free blocks and tail slots."""

    return HEADS * (placement.pool_blocks * placement.block - layout.tokens)


def cache_sentinel_rows(layout: DecodeLayout, stride: int) -> int:
    """The K rows of a contiguous cache that hold the sentinel: the pad rows."""

    return HEADS * (layout.sequences * stride - layout.tokens)


@dataclass(frozen=True)
class PagedOutput:
    """What one kernel side's output showed in one case."""

    buffer_sha256: str
    identical_repeats: bool
    max_abs_error: float
    max_bound_ratio: float
    differing_from_rounded_reference: int

    def to_mapping(self) -> dict[str, object]:
        """Return the output as a report records it."""

        return {
            "buffer_sha256": self.buffer_sha256,
            "identical_repeats": self.identical_repeats,
            "max_abs_error": self.max_abs_error,
            "max_bound_ratio": self.max_bound_ratio,
            "differing_from_rounded_reference": self.differing_from_rounded_reference,
        }


def _buffer(result: object, size: int, where: str) -> numpy.ndarray:
    if (
        not isinstance(result, numpy.ndarray)
        or result.dtype != numpy.float32
        or result.shape != (size,)
    ):
        raise MetalPagedError(f"{where} returned no float32 buffer of its layout")
    return numpy.ascontiguousarray(result)


def compare(
    output: numpy.ndarray,
    reference: DecodeReference,
    bound: numpy.ndarray,
    head_dim: int,
    where: str,
) -> tuple[numpy.ndarray, float, int]:
    """Check the rows of one flat O buffer; return the errors, ratio and count."""

    rows = gather_groups(output, reference.groups, head_dim)
    if not numpy.all(numpy.isfinite(rows)):
        raise MetalPagedError(f"{where}: an output is not finite")
    error = numpy.abs(rows.astype(numpy.float64) - reference.output)
    ratio = float(numpy.max(error / bound))
    if not ratio <= 1.0:
        raise MetalPagedError(f"{where}: a value exceeds its bound by {ratio!r}")
    rounded = reference.output.astype(numpy.float32).view(numpy.uint32)
    differing = int(numpy.count_nonzero(rows.view(numpy.uint32) != rounded))
    return error, ratio, differing


def check_side(
    backend: object,
    inputs: object,
    reference: DecodeReference,
    side: str,
    repeats: int,
    label: str,
    **cache: object,
) -> PagedOutput:
    """Run one kernel side ``repeats`` times on one case, under the rules."""

    layout = inputs.layout
    d = layout.head_dim
    runs = []
    for number in range(1, repeats + 1):
        where = f"{label} {side}: repeat {number} of {repeats}"
        run = _buffer(
            backend.run(inputs, side, guard=OUTPUT_GUARD, **cache),
            (layout.groups + OUTPUT_GUARD) * d,
            where,
        )
        guard_bits = run.reshape(-1, d)[layout.groups :].view(numpy.uint32)
        if numpy.any(guard_bits != SENTINEL_BITS):
            raise MetalPagedError(f"{where}: a store escaped into a guard row")
        runs.append((run, *compare(run, reference, reference.bound, d, where)))
    first, error, ratio, differing = runs[0]
    bits = first.view(numpy.uint32)
    return PagedOutput(
        buffer_sha256=float32_sha256(first),
        identical_repeats=all(
            numpy.array_equal(run.view(numpy.uint32), bits) for run, *_ in runs[1:]
        ),
        max_abs_error=float(error.max()),
        max_bound_ratio=ratio,
        differing_from_rounded_reference=differing,
    )


@dataclass(frozen=True)
class PagedCaseRecord:
    """One correctness case: inputs, placements, references and kernel outputs."""

    index: int
    case: PagedCase
    repeats: int
    digests: dict[str, str]
    placements: dict[str, dict[str, object]]
    contiguous: dict[str, int]
    reference: dict[str, object]
    outputs: dict[str, dict[str, object]]

    def to_mapping(self) -> dict[str, object]:
        """Return the case with its digests, placements, launches and outputs."""

        return {
            "index": self.index,
            "case": self.case.to_mapping(),
            "layout": self.case.layout().to_mapping(),
            "repeats": self.repeats,
            **self.digests,
            "placements": self.placements,
            "contiguous": self.contiguous,
            **self.reference,
            "outputs": self.outputs,
        }


def check_case(
    backend: object, *, seed: int, index: int, case: PagedCase, repeats: int
) -> PagedCaseRecord:
    """Run one case on P1 at each block size and on C1, under the rules."""

    require_size(index, "case index", 0, MAX_INDEX)
    if not isinstance(case, PagedCase):
        raise TypeError("case must be a PagedCase")
    layout = case.layout()
    inputs = decode_inputs(seed, CORRECTNESS_STREAM, index, layout, case.inputs)
    reference = decode_reference(inputs)
    stride = layout.longest + CONTIGUOUS_PAD
    placements = {
        side_block(side): place_blocks(
            seed, CORRECTNESS_STREAM, index, layout, side_block(side), case.free_blocks
        )
        for side in PAGED_SIDES
    }
    label = f"case {index} ({layout.sequences} sequences, longest {layout.longest})"
    outputs = {}
    for side in KERNEL_SIDES:
        cache = (
            {"placement": placements[side_block(side)]}
            if side in PAGED_SIDES
            else {"stride": stride}
        )
        outputs[side] = {
            "launch": launch_mapping(side, layout),
            **check_side(
                backend, inputs, reference, side, repeats, label, **cache
            ).to_mapping(),
        }
    return PagedCaseRecord(
        index=index,
        case=case,
        repeats=repeats,
        digests=inputs.digests(),
        placements={
            str(block): {
                **placement.to_mapping(),
                "sentinel_rows": pool_sentinel_rows(layout, placement),
            }
            for block, placement in placements.items()
        },
        contiguous={
            "stride": stride,
            "sentinel_rows": cache_sentinel_rows(layout, stride),
        },
        reference={
            "reference_sha256": float64_digest(reference.output),
            "bound_sha256": float64_digest(reference.bound),
            "max_score": reference.max_score,
            "unscaled_exp_overflows": unscaled_exp_overflows(reference),
        },
        outputs=outputs,
    )
