"""Per-rank model-state bytes of DDP and ZeRO stages 1 to 3, from declared bytes.

The ZeRO paper (arXiv:1910.02054) gives one rule for the four strategies in
Sections 3.1 and 5. Mixed-precision Adam holds 2 bytes of fp16 parameters,
2 bytes of fp16 gradients and K = 12 bytes of fp32 optimizer states for each
parameter. Stage 1 keeps 1/N of the optimizer states on each of N ranks.
Stage 2 also keeps 1/N of the gradients, and stage 3 also keeps 1/N of the
parameters. The FSDP names are NO_SHARD for DDP, SHARD_GRAD_OP for stage 2
and FULL_SHARD for stage 3. FSDP has no stage 1: ZeroRedundancyOptimizer on
top of DDP gives it.

This module applies that rule exactly, in two forms:

- ``paper_bytes`` is the paper formula with real division, as a Fraction:
  replicated bytes x Psi + sharded bytes x Psi / N.
- ``padded_bytes`` pads the flat parameter to a multiple of N, as FSDP does,
  so a rank holds ceil(Psi / N) elements of each sharded family. The two
  forms differ by less than the sharded bytes of one parameter. For stage 1
  this is the Pos layout of the paper, not the layout of
  ZeroRedundancyOptimizer: that optimizer puts each whole parameter on one
  rank and adds no padding, so its ranks can hold different counts.

It is a model of model states only. Activations, temporary buffers, memory
fragmentation, the CUDA context and allocator caches are not in it, so a
row that fits is a necessary condition for a run, not proof of one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from .fsdp_config import FAMILIES, STRATEGIES, FsdpConfig, FsdpLabError, decimal_value
from .matmul_model_traffic import decimal_text, ratio_mapping

LABEL = "declared_model_of_model_states"
# The config declares each byte count and the GB unit, so no rule line names one.
RULE = (
    "bytes per parameter = parameters + gradients + optimizer states K, with "
    "the declared bytes of each family in bytes_per_parameter",
    "a strategy replicates some families and shards the rest over N ranks",
    "paper_bytes = replicated bytes * Psi + sharded bytes * Psi / N",
    "shard_elements = ceil(Psi / N): the flat parameter is padded to N * shard",
    "padded_bytes = replicated bytes * Psi + sharded bytes * shard_elements",
    "gigabytes = bytes / gigabyte_bytes, the declared unit of the config",
)
OMITTED = (
    "activations and activation checkpoints",
    "temporary buffers such as fused gradient buckets and all-gather outputs",
    "memory fragmentation and allocator caches",
    "the CUDA context and library workspaces",
)
CHECK_RULE = (
    "a printed value passes when it is within one unit of its last printed "
    "digit of the model value, because the paper rounds some values and "
    "truncates others"
)


@dataclass(frozen=True)
class RankStates:
    """The model states that one rank holds under one strategy."""

    strategy: str
    parameters: int
    world_size: int
    shard_elements: int
    padding_elements: int
    family_bytes: tuple[tuple[str, int], ...]
    paper_bytes: Fraction

    @property
    def padded_bytes(self) -> int:
        return sum(size for _, size in self.family_bytes)

    def to_mapping(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "parameters": self.parameters,
            "world_size": self.world_size,
            "shard_elements": self.shard_elements,
            "padding_elements": self.padding_elements,
            "family_bytes": dict(self.family_bytes),
            "padded_bytes": self.padded_bytes,
            "paper_bytes": ratio_mapping(self.paper_bytes),
        }


def _count(value: object, name: str, high: int) -> int:
    if type(value) is not int or not 1 <= value <= high:
        raise FsdpLabError(f"{name} must be an integer in [1, {high}]")
    return value


def rank_states(
    config: FsdpConfig, strategy: str, parameters: int, world_size: int
) -> RankStates:
    """Return the bytes that each rank holds for one strategy, Psi and N."""

    if type(config) is not FsdpConfig:
        raise TypeError("config must be FsdpConfig")
    if strategy not in STRATEGIES:
        raise FsdpLabError(f"strategy must be one of {STRATEGIES}")
    psi = _count(parameters, "parameters", 10**13)
    ranks = _count(world_size, "world_size", 1 << 20)
    sharded = config.strategy(strategy).sharded
    states = config.model_states
    shard = -(-psi // ranks)
    family_bytes = []
    paper = Fraction(0)
    for family in FAMILIES:
        width = states.bytes_per_parameter(family)
        if family in sharded:
            family_bytes.append((family, width * shard))
            paper += Fraction(width * psi, ranks)
        else:
            family_bytes.append((family, width * psi))
            paper += width * psi
    return RankStates(
        strategy=strategy,
        parameters=psi,
        world_size=ranks,
        shard_elements=shard if sharded else psi,
        padding_elements=ranks * shard - psi if sharded else 0,
        family_bytes=tuple(family_bytes),
        paper_bytes=paper,
    )


def memory_rows(config: FsdpConfig) -> list[RankStates]:
    """Return every declared model size, world size and strategy, in that order."""

    return [
        rank_states(config, strategy, size.parameters, world_size)
        for size in config.model_sizes
        for world_size in config.world_sizes
        for strategy in STRATEGIES
    ]


def gigabytes(config: FsdpConfig, value: int | Fraction) -> Fraction:
    """Return bytes in the paper's GB unit, exactly."""

    return Fraction(value) / config.model_states.gigabyte_bytes.value


def printed_form(model: Fraction, printed: str) -> str:
    """Name how a printed figure relates to the exact model value.

    ``exact`` when they are equal, ``rounded`` when rounding half up at the
    printed places gives it, ``truncated`` when only cutting the digits does,
    and ``other`` otherwise.
    """

    value = decimal_value(printed, "printed value")
    places = max(0, -Decimal(printed).as_tuple().exponent)
    scale = 10**places
    if model == value:
        return "exact"
    if Fraction(math.floor(model * scale + Fraction(1, 2)), scale) == value:
        return "rounded"
    if Fraction(math.floor(model * scale), scale) == value:
        return "truncated"
    return "other"


def _check(
    config: FsdpConfig, strategy: str, parameters: int, world_size: int, printed: str
) -> dict[str, object]:
    model = gigabytes(
        config, rank_states(config, strategy, parameters, world_size).paper_bytes
    )
    places = max(0, -Decimal(printed).as_tuple().exponent)
    unit = Fraction(1, 10**places)
    return {
        "strategy": strategy,
        "parameters": parameters,
        "world_size": world_size,
        "printed_gigabytes": printed,
        "model_gigabytes": ratio_mapping(model),
        "printed_form": printed_form(model, printed),
        "within_one_unit": abs(model - decimal_value(printed, "printed")) < unit,
    }


def paper_check(config: FsdpConfig) -> dict[str, object]:
    """Compare the model with every figure of Figure 1 and Table 1."""

    reference = config.paper_reference
    figure = [
        _check(
            config,
            value.strategy,
            reference.figure_parameters,
            reference.figure_world_size,
            value.gigabytes,
        )
        for value in reference.figure_values
    ]
    table = []
    for row in reference.table_rows:
        for model, cells in zip(reference.table_models, row.gigabytes):
            for strategy, printed in zip(reference.table_strategies, cells):
                table.append(
                    {
                        "label": model.label,
                        **_check(
                            config, strategy, model.parameters, row.world_size, printed
                        ),
                    }
                )
    checks = figure + table
    return {
        "rule": CHECK_RULE,
        "figure_1": figure,
        "table_1": table,
        "all_within_one_unit": all(item["within_one_unit"] for item in checks),
        "forms": {
            form: sum(item["printed_form"] == form for item in checks)
            for form in ("exact", "rounded", "truncated", "other")
        },
    }


def memory_section(config: FsdpConfig) -> dict[str, object]:
    """Return the memory model and its paper check as JSON-safe data."""

    labels = {size.parameters: size.label for size in config.model_sizes}
    return {
        "label": LABEL,
        "rule": list(RULE),
        "omitted": list(OMITTED),
        "bytes_per_parameter": {
            family: config.model_states.bytes_per_parameter(family)
            for family in FAMILIES
        },
        "rows": [
            {"label": labels[row.parameters], **row.to_mapping()}
            for row in memory_rows(config)
        ],
        "paper_check": paper_check(config),
    }


def gigabyte_text(config: FsdpConfig, value: int | Fraction, places: int = 3) -> str:
    """Write bytes as GB with ``places`` decimals, rounded half to even."""

    return decimal_text(gigabytes(config, value), places)
