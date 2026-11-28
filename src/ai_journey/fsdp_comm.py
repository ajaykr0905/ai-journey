"""Per-step communication volume of DDP and ZeRO stages 1 to 3, step by step.

Section 7 of the ZeRO paper counts the elements that each rank sends in one
training step: 2 Psi for DDP and for stages 1 and 2, and 3 Psi for stage 3.
Those counts are the large-N limits of a ring. This module derives the exact
ring count of each collective and adds up the schedule of each strategy:

1. A ring reduce-scatter splits Psi elements into N chunks of Psi / N. In
   each of N - 1 steps, a rank sends one chunk and adds the chunk that it
   receives. A rank sends (N - 1) / N x Psi elements.
2. A ring all-gather starts with one chunk on each rank. In each of N - 1
   steps, a rank forwards one chunk. A rank sends (N - 1) / N x Psi.
3. DDP all-reduces the gradients: step 1, then step 2. That is
   2 (N - 1) / N x Psi, which goes to the paper's 2 Psi as N grows.
4. Stages 1 and 2 reduce-scatter the gradients, and after the optimizer step
   they all-gather the updated parameters: also 2 (N - 1) / N x Psi.
5. Stage 3 all-gathers the parameters before the forward pass, frees them,
   and all-gathers them again before the backward pass. Then it
   reduce-scatters the gradients: 3 (N - 1) / N x Psi, which is 1.5 times
   DDP at every N.

With padding, each chunk holds ceil(Psi / N) elements, so one collective
sends (N - 1) x ceil(Psi / N) elements. ``distributed_capacity`` counts its
ring the same way. Bytes are elements times the declared fp16 width.

This is a volume model, not a time model. No bandwidth, latency, overlap or
bucket count enters it, and no collective ran.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from .fsdp_config import STRATEGIES, FsdpConfig, FsdpLabError
from .matmul_model_traffic import ratio_mapping

LABEL = "declared_model_of_communication_volume"
OPERATIONS = ("reduce_scatter", "all_gather")
DERIVATION = (
    "A ring reduce-scatter splits Psi elements into N chunks of Psi / N. In "
    "each of N - 1 steps a rank sends one chunk and adds the chunk that it "
    "receives, so a rank sends (N - 1) / N * Psi elements.",
    "A ring all-gather starts with one chunk on each rank. In each of N - 1 "
    "steps a rank forwards one chunk, so a rank sends (N - 1) / N * Psi.",
    "An all-reduce is a reduce-scatter and then an all-gather: " "2 (N - 1) / N * Psi.",
    "A strategy that runs k of these collectives on Psi elements sends "
    "k (N - 1) / N * Psi per rank. As N grows, this goes to k * Psi, the count "
    "of the paper.",
    "With padding a chunk holds ceil(Psi / N) elements, so a collective sends "
    "(N - 1) * ceil(Psi / N) elements per rank.",
)
OMITTED = (
    "bandwidth, latency and the time of a step",
    "overlap of communication with computation",
    "the number of buckets or FSDP units, which sets the number of calls",
    "the reduction of the loss and of any metric",
)
DAY57_NOTE = (
    "The Day 57 schedule in zero_planning counts an all-reduce and an "
    "all-gather for stage 1, the schedule of ZeroRedundancyOptimizer on top "
    "of DDP. It counts one parameter all-gather for stage 3, the schedule that "
    "keeps the gathered parameters from the forward to the backward pass."
)


@dataclass(frozen=True)
class Collective:
    """One collective of a training step and the reason for it."""

    phase: str
    operation: str
    tensor: str
    reason: str

    def to_mapping(self) -> dict[str, str]:
        return {
            "phase": self.phase,
            "operation": self.operation,
            "tensor": self.tensor,
            "reason": self.reason,
        }


SCHEDULES: Mapping[str, tuple[Collective, ...]] = MappingProxyType(
    {
        "ddp": (
            Collective(
                "backward",
                "reduce_scatter",
                "gradients",
                "first half of the gradient all-reduce: one summed chunk per rank",
            ),
            Collective(
                "backward",
                "all_gather",
                "gradients",
                "second half of the all-reduce: every rank gets every summed chunk",
            ),
        ),
        "zero-1": (
            Collective(
                "after_backward",
                "reduce_scatter",
                "gradients",
                "a rank needs the summed gradients of its optimizer shard only",
            ),
            Collective(
                "after_optimizer_step",
                "all_gather",
                "parameters",
                "a rank updated one shard; every rank needs every parameter",
            ),
        ),
        "zero-2": (
            Collective(
                "backward",
                "reduce_scatter",
                "gradients",
                "a rank keeps the summed gradients of its own shard only",
            ),
            Collective(
                "after_optimizer_step",
                "all_gather",
                "parameters",
                "a rank updated one shard; every rank needs every parameter",
            ),
        ),
        "zero-3": (
            Collective(
                "before_forward",
                "all_gather",
                "parameters",
                "a rank holds one shard; the forward pass needs every parameter",
            ),
            Collective(
                "before_backward",
                "all_gather",
                "parameters",
                "the forward pass freed the gathered parameters; backward needs them",
            ),
            Collective(
                "backward",
                "reduce_scatter",
                "gradients",
                "a rank keeps the summed gradients of its own shard only",
            ),
        ),
    }
)


@dataclass(frozen=True)
class StepVolume:
    """The elements and bytes that one rank sends in one training step."""

    strategy: str
    parameters: int
    world_size: int
    collectives: int
    exact_elements: Fraction
    padded_elements: int
    element_bytes: int

    @property
    def factor(self) -> Fraction:
        """Return elements sent per rank divided by Psi, without padding."""

        return self.exact_elements / self.parameters

    @property
    def padded_bytes(self) -> int:
        return self.padded_elements * self.element_bytes

    def to_mapping(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "parameters": self.parameters,
            "world_size": self.world_size,
            "collectives": self.collectives,
            "factor": ratio_mapping(self.factor),
            "exact_elements": ratio_mapping(self.exact_elements),
            "padded_elements": self.padded_elements,
            "padded_bytes": self.padded_bytes,
        }


def _count(value: object, name: str, high: int) -> int:
    if type(value) is not int or not 1 <= value <= high:
        raise FsdpLabError(f"{name} must be an integer in [1, {high}]")
    return value


def ring_phase(parameters: int, world_size: int) -> tuple[Fraction, int]:
    """Return what one rank sends in one ring reduce-scatter or all-gather.

    The first value is (N - 1) / N x Psi; the second pads each chunk to
    ceil(Psi / N) elements.
    """

    psi = _count(parameters, "parameters", 10**13)
    ranks = _count(world_size, "world_size", 1 << 20)
    chunk = -(-psi // ranks)
    return Fraction((ranks - 1) * psi, ranks), (ranks - 1) * chunk


def step_volume(
    config: FsdpConfig, strategy: str, parameters: int, world_size: int
) -> StepVolume:
    """Add up the ring phases of one strategy's schedule for Psi and N."""

    if type(config) is not FsdpConfig:
        raise TypeError("config must be FsdpConfig")
    if strategy not in STRATEGIES:
        raise FsdpLabError(f"strategy must be one of {STRATEGIES}")
    exact, padded = ring_phase(parameters, world_size)
    count = len(SCHEDULES[strategy])
    return StepVolume(
        strategy=strategy,
        parameters=parameters,
        world_size=world_size,
        collectives=count,
        exact_elements=count * exact,
        padded_elements=count * padded,
        element_bytes=int(config.communication.element_bytes.value),
    )


def volume_rows(config: FsdpConfig) -> list[StepVolume]:
    """Return every declared model size, world size and strategy, in that order."""

    return [
        step_volume(config, strategy, size.parameters, world_size)
        for size in config.model_sizes
        for world_size in config.world_sizes
        for strategy in STRATEGIES
    ]


def strategy_summary(config: FsdpConfig) -> list[dict[str, object]]:
    """Return each schedule, its factor k (N - 1) / N and the paper's k."""

    rows = []
    for strategy in STRATEGIES:
        schedule = SCHEDULES[strategy]
        count = len(schedule)
        paper = config.communication.paper_factor(strategy)
        rows.append(
            {
                "strategy": strategy,
                "collectives": [item.to_mapping() for item in schedule],
                "factor": f"{count} (N - 1) / N",
                "limit": count,
                "paper_factor": paper,
                "matches_paper": count == paper,
                "ratio_to_ddp": ratio_mapping(Fraction(count, len(SCHEDULES["ddp"]))),
            }
        )
    return rows


def communication_section(config: FsdpConfig) -> dict[str, object]:
    """Return the derivation, the schedules and every volume row as JSON data."""

    labels = {size.parameters: size.label for size in config.model_sizes}
    summary = strategy_summary(config)
    return {
        "label": LABEL,
        "derivation": list(DERIVATION),
        "omitted": list(OMITTED),
        "day57_note": DAY57_NOTE,
        "element_bytes": int(config.communication.element_bytes.value),
        "strategies": summary,
        "all_match_paper": all(item["matches_paper"] for item in summary),
        "rows": [
            {"label": labels[row.parameters], **row.to_mapping()}
            for row in volume_rows(config)
        ],
    }
