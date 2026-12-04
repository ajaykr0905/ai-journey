"""Exact simulation of FSDP parameter sharding: flatten, pad, split.

FSDP1 keeps the parameters of one wrapped unit in one FlatParameter. The
torch 2.15.0 source declares the steps, and this module copies them:

1. Flatten the unit's parameters in registration order. With
   ``use_orig_params=True``, put alignment padding before each parameter so
   that it starts at a multiple of 16 bytes, and pad the end to a multiple
   of N. That padding holds the value 42.
2. Split the flat parameter like ``torch.chunk``: a chunk of
   ceil(numel / N) elements for each rank, in rank order.
3. Pad a short or empty last chunk with zeros up to the chunk size, and
   record the count as ``shard_numel_padded``.

FSDP2 ``fully_shard`` does not flatten. It splits each parameter on
dimension 0 like ``torch.chunk``, pads each local part with zero rows up to
ceil(rows / N), and keeps the padded part.

``partition_parameter_groups`` of Day 56 splits without padding and spreads
the remainder over the first ranks. That is a byte budget, not the torch
layout, so the real check here compares torch with this module only.

Each element of the toy model has the value (i + 1) / value_denominator,
where i counts elements in registration order. Every value is exact in
float32, so a shard compares with torch bit for bit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from .fsdp_config import FsdpLabError, Layer, ShardCase, Sharding

LABEL = "exact_simulation_of_torch_2_15_sharding"
FLAT_RULE = (
    "flatten the unit's parameters in registration order",
    "with use_orig_params, pad before each parameter to a multiple of "
    "alignment_bytes / element_bytes elements, and pad the end to a multiple "
    "of N, with the alignment padding value",
    "chunk = ceil(unpadded_numel / N); rank r holds [r * chunk, (r + 1) * chunk)",
    "elements past unpadded_numel are shard padding with the shard padding value",
    "NO_SHARD keeps the whole flat parameter on every rank",
)
PER_PARAMETER_RULE = (
    "split each parameter on dimension 0 into chunks of ceil(rows / N) rows",
    "rank r holds rows [r * chunk, (r + 1) * chunk) that exist, maybe none",
    "pad each local part with zero rows up to chunk rows",
)


class FsdpShardError(FsdpLabError):
    """Raised when a sharding layout request is invalid."""


@dataclass(frozen=True)
class TensorSpec:
    """One parameter: its name in the unit, its shape and its model offset."""

    name: str
    shape: tuple[int, ...]
    offset: int

    @property
    def numel(self) -> int:
        count = 1
        for size in self.shape:
            count *= size
        return count


@dataclass(frozen=True)
class Segment:
    """A run of a flat parameter: one parameter or one padding block."""

    kind: str
    tensor: TensorSpec | None
    start: int
    numel: int


def _world(value: object) -> int:
    if type(value) is not int or not 1 <= value <= 1 << 20:
        raise FsdpShardError("world_size must be an integer in [1, 1048576]")
    return value


def model_parameters(layers: tuple[Layer, ...]) -> tuple[tuple[int, TensorSpec], ...]:
    """Return (layer index, parameter) pairs with model names and offsets."""

    pairs = []
    offset = 0
    for index, layer in enumerate(layers):
        for name, shape in layer.parameter_shapes():
            spec = TensorSpec(f"{index}.{name}", tuple(shape), offset)
            pairs.append((index, spec))
            offset += spec.numel
    return tuple(pairs)


def case_units(
    sharding: Sharding, case: ShardCase
) -> tuple[tuple[str, tuple[TensorSpec, ...]], ...]:
    """Return the units that own parameters, with names as each unit sees them.

    A root wrap gives one unit, ``""``, whose names keep the layer index. A
    per-layer wrap gives one unit per layer, named by the layer index, whose
    names drop it, as FSDP1 records them.
    """

    if type(sharding) is not Sharding or type(case) is not ShardCase:
        raise TypeError("sharding and case must be Sharding and ShardCase")
    pairs = model_parameters(sharding.layers)
    if case.wrap == "root":
        return (("", tuple(spec for _, spec in pairs)),)
    units = []
    for index in range(len(sharding.layers)):
        specs = tuple(
            TensorSpec(spec.name.split(".", 1)[1], spec.shape, spec.offset)
            for owner, spec in pairs
            if owner == index
        )
        if specs:
            units.append((str(index), specs))
    return tuple(units)


def flat_segments(
    parameters: tuple[TensorSpec, ...], *, world_size: int, align_numel: int
) -> tuple[Segment, ...]:
    """Lay out one FlatParameter with its alignment and world-size padding."""

    world = _world(world_size)
    if type(align_numel) is not int or align_numel < 0:
        raise FsdpShardError("align_numel must be a nonnegative integer")
    if not parameters:
        raise FsdpShardError("a flat parameter needs at least one parameter")
    segments = []
    total = 0
    for spec in parameters:
        if align_numel:
            pad = align_numel - total % align_numel
            if 0 < pad < align_numel:
                segments.append(Segment("alignment_padding", None, total, pad))
                total += pad
        segments.append(Segment("parameter", spec, total, spec.numel))
        total += spec.numel
    if align_numel:
        pad = world - total % world
        if 0 < pad < world:
            segments.append(Segment("world_size_padding", None, total, pad))
    return tuple(segments)


def _info(segment: Segment, start: int, end: int) -> list[object]:
    """Return torch's _ShardParamInfo for one parameter and an inclusive range."""

    first = segment.start
    last = segment.start + segment.numel - 1
    if not (start <= last and end >= first):
        return [False, None, None, None, None]
    if start <= first:
        intra_start, offset = 0, first - start
    else:
        intra_start, offset = start - first, 0
    intra_end = min(last, end) - first
    return [True, offset, intra_end - intra_start + 1, intra_start, intra_end]


def _value(index: int, denominator: int) -> float:
    return float(Fraction(index + 1, denominator))


def flat_rank_record(
    unit: str,
    parameters: tuple[TensorSpec, ...],
    *,
    world_size: int,
    rank: int,
    sharded: bool,
    align_numel: int,
    sharding: Sharding,
) -> dict[str, object]:
    """Return what one rank holds of one FlatParameter, as torch records it."""

    world = _world(world_size)
    if type(rank) is not int or not 0 <= rank < world:
        raise FsdpShardError("rank must be inside the world")
    if type(sharded) is not bool:
        raise FsdpShardError("sharded must be a bool")
    segments = flat_segments(parameters, world_size=world, align_numel=align_numel)
    unpadded = segments[-1].start + segments[-1].numel
    if sharded:
        chunk = -(-unpadded // world)
        start = rank * chunk
    else:
        chunk, start = unpadded, 0
    end = start + chunk - 1
    padding_value = {
        "alignment_padding": sharding.alignment_padding_value.value,
        "world_size_padding": sharding.alignment_padding_value.value,
    }
    values = []
    for position in range(start, start + chunk):
        if position >= unpadded:
            values.append(float(sharding.shard_padding_value.value))
            continue
        segment = next(
            item
            for item in segments
            if item.start <= position < item.start + item.numel
        )
        if segment.kind == "parameter":
            index = segment.tensor.offset + position - segment.start
            values.append(_value(index, sharding.value_denominator))
        else:
            values.append(float(padding_value[segment.kind]))
    return {
        "unit": unit,
        "kind": "flat_parameter",
        "fqns": [spec.name for spec in parameters],
        "numels_with_padding": [segment.numel for segment in segments],
        "is_padding_mask": [segment.kind != "parameter" for segment in segments],
        "unpadded_numel": unpadded,
        "sharded_numel": chunk,
        "shard_numel_padded": max(0, start + chunk - max(start, unpadded)),
        "infos": [
            _info(segment, start, end)
            for segment in segments
            if segment.kind == "parameter"
        ],
        "values": values,
    }


def per_parameter_rank_record(
    unit: str,
    parameters: tuple[TensorSpec, ...],
    *,
    world_size: int,
    rank: int,
    sharding: Sharding,
) -> dict[str, object]:
    """Return what one rank holds of each parameter under FSDP2 dim-0 sharding."""

    world = _world(world_size)
    if type(rank) is not int or not 0 <= rank < world:
        raise FsdpShardError("rank must be inside the world")
    records = []
    for spec in parameters:
        rows = spec.shape[0]
        row_numel = spec.numel // rows
        chunk = -(-rows // world)
        local = max(0, min(chunk, rows - rank * chunk))
        first = spec.offset + rank * chunk * row_numel
        values = [
            _value(first + index, sharding.value_denominator)
            for index in range(local * row_numel)
        ]
        values += [float(sharding.per_parameter_padding_value.value)] * (
            (chunk - local) * row_numel
        )
        records.append(
            {
                "shape": list(spec.shape),
                "sharded_shape": [local, *spec.shape[1:]],
                "padded_shape": [chunk, *spec.shape[1:]],
                "values": values,
            }
        )
    return {"unit": unit, "kind": "per_parameter", "parameters": records}


def expected_rank_record(
    sharding: Sharding, case: ShardCase, world_size: int, rank: int
) -> dict[str, object]:
    """Return the record that one torch rank must write for one case."""

    units = case_units(sharding, case)
    if case.api == "fsdp2":
        records = [
            per_parameter_rank_record(
                name, specs, world_size=world_size, rank=rank, sharding=sharding
            )
            for name, specs in units
        ]
    else:
        records = [
            flat_rank_record(
                name,
                specs,
                world_size=world_size,
                rank=rank,
                sharded=case.strategy != "NO_SHARD",
                align_numel=sharding.alignment_numel if case.use_orig_params else 0,
                sharding=sharding,
            )
            for name, specs in units
        ]
    return {"case": case.key, "units": records}


def held_elements(record: Mapping[str, object]) -> int:
    """Count the elements that one rank stores for one unit, padding included."""

    if record["kind"] == "flat_parameter":
        return len(record["values"])
    return sum(len(item["values"]) for item in record["parameters"])


def parameter_elements(record: Mapping[str, object]) -> int:
    """Count the stored elements that belong to a parameter, not to padding."""

    if record["kind"] == "flat_parameter":
        return sum(info[2] for info in record["infos"] if info[0])
    total = 0
    for item in record["parameters"]:
        count = 1
        for size in item["sharded_shape"]:
            count *= size
        total += count
    return total


def case_summary(
    sharding: Sharding, case: ShardCase, world_size: int
) -> dict[str, object]:
    """Return the simulated layout of one case over every rank of one world.

    ``padding`` adds, over the ranks, the stored elements that belong to no
    parameter. NO_SHARD stores every parameter on every rank, so its
    ``copies`` is the world size.
    """

    ranks = [
        expected_rank_record(sharding, case, world_size, rank)
        for rank in range(world_size)
    ]
    units = []
    for index, (name, specs) in enumerate(case_units(sharding, case)):
        records = [record["units"][index] for record in ranks]
        held = [held_elements(record) for record in records]
        owned = [parameter_elements(record) for record in records]
        elements = sum(spec.numel for spec in specs)
        units.append(
            {
                "unit": name,
                "parameters": [spec.name for spec in specs],
                "elements": elements,
                "held_per_rank": held,
                "parameter_elements_per_rank": owned,
                "copies": sum(owned) // elements,
                "padding": sum(held) - sum(owned),
            }
        )
    return {
        "case": case.key,
        "api": case.api,
        "strategy": case.strategy,
        "wrap": case.wrap,
        "use_orig_params": case.use_orig_params,
        "world_size": world_size,
        "units": units,
        "elements": sum(unit["elements"] for unit in units),
        "padding": sum(unit["padding"] for unit in units),
    }


def sharding_section(sharding: Sharding) -> dict[str, object]:
    """Return the simulated layout of every declared case and world size."""

    return {
        "label": LABEL,
        "flat_rule": list(FLAT_RULE),
        "per_parameter_rule": list(PER_PARAMETER_RULE),
        "elements": sharding.element_count,
        "cases": [
            case_summary(sharding, case, world_size)
            for case in sharding.cases
            for world_size in sharding.world_sizes
        ],
    }
