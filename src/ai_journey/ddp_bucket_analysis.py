"""Every derived scaling number, rebuilt from the raw rank samples without torch.

A distributed step ends when its slowest rank ends, so each step's duration
is the largest over ranks. For one point (world size, mode, cap) the steps of
all rounds are pooled and summarized by nearest-rank median and IQR. The
parts follow from the same samples:

- step: forward + backward (with the bucketed all-reduce) + SGD update;
- compute: the local forward and backward under ``no_sync`` + the update;
- exposed communication: median step - median compute, the time that the
  backward pass did not hide;
- hidden communication: median bucket all-reduce alone - exposed, which is
  negative when communication beside compute costs more than alone.

Strong scaling efficiency is T1 / (n x Tn) with T1 and Tn the median steps
at one and n ranks for the same cap. Weak scaling efficiency is T1 / Tn.
Both split exactly into a compute share and a communication share whose sum
is 1 / efficiency, because exposed communication is defined as the gap.
"""

from __future__ import annotations

import math

from .ddp_bucket_config import (
    MODES,
    DdpBucketConfig,
    planned_configurations,
    planned_world_order,
    rows_per_rank,
    runs_correctness,
)
from .ddp_bucket_correctness import check_ranks_agree
from .ddp_bucket_models import parameter_specs
from .ddp_bucket_sim import DdpBucketError, same_json
from .memory_access_benchmark import summarize_timings
from .serving_analysis import nearest_rank_percentile

SERIES = (
    "forward_ns",
    "backward_ns",
    "optimizer_ns",
    "local_forward_ns",
    "local_backward_ns",
)
_POINT = {
    "mode",
    "bucket_cap_mb",
    "rows_per_rank",
    "global_rows",
    "bucket_bytes",
    *SERIES,
    "allreduce_buckets_ns",
}
_RANK = {
    "rank",
    "world_size",
    "round",
    "torch_version",
    "torch_threads",
    "correctness",
    "configurations",
    "gradient_bytes",
    "allreduce_full_ns",
}
_LAUNCH = {
    "round",
    "world_size",
    "load_average_before",
    "load_average_after",
    "correctness",
    "ranks",
}


def _samples(values: object, label: str, count: int) -> tuple[int, ...]:
    if (
        type(values) is not list
        or len(values) != count
        or any(type(value) is not int or value <= 0 for value in values)
    ):
        raise DdpBucketError(f"{label} must hold {count} positive integer samples")
    return tuple(values)


def load_triple(values: object, label: str) -> list[float]:
    """Three nonnegative finite load averages, as ``os.getloadavg`` returns."""

    if (
        type(values) is not list
        or len(values) != 3
        or any(
            type(value) is not float or not math.isfinite(value) or value < 0
            for value in values
        )
    ):
        raise DdpBucketError(f"{label} must be three nonnegative floats")
    return values


def validate_launches(config: DdpBucketConfig, launches: object) -> None:
    """Refuse raw launches that do not follow the plan, field by field."""

    plan = config.scaling
    planned = [
        (round_index, world)
        for round_index in range(plan.rounds)
        for world in planned_world_order(config, round_index)
    ]
    if type(launches) is not list or len(launches) != len(planned):
        raise DdpBucketError("the sweep must hold every planned launch")
    gradient = sum(spec.nbytes for spec in parameter_specs("gpt2", config.model))
    for launch, (round_index, world) in zip(launches, planned):
        if type(launch) is not dict or set(launch) != _LAUNCH:
            raise DdpBucketError("launch fields do not match")
        if not same_json([launch["round"], launch["world_size"]], [round_index, world]):
            raise DdpBucketError("launches are not in plan order")
        load_triple(launch["load_average_before"], "launch load before")
        load_triple(launch["load_average_after"], "launch load after")
        ranks = launch["ranks"]
        if type(ranks) is not list or len(ranks) != world:
            raise DdpBucketError("a launch must hold one output for each rank")
        pairs = planned_configurations(config, round_index)
        for rank, output in enumerate(ranks):
            if type(output) is not dict or set(output) != _RANK:
                raise DdpBucketError("rank output fields do not match")
            if not same_json(
                [
                    output["rank"],
                    output["world_size"],
                    output["round"],
                    output["gradient_bytes"],
                    output["torch_threads"],
                ],
                [rank, world, round_index, gradient, 1],
            ):
                raise DdpBucketError("a rank output does not follow its launch")
            if type(output["torch_version"]) is not str:
                raise DdpBucketError("torch_version must be a string")
            _samples(
                output["allreduce_full_ns"], "full all-reduce", plan.allreduce_repeats
            )
            points = output["configurations"]
            if type(points) is not list or len(points) != len(pairs):
                raise DdpBucketError("a rank must time every planned point")
            for point, (mode, cap) in zip(points, pairs):
                if type(point) is not dict or set(point) != _POINT:
                    raise DdpBucketError("point fields do not match")
                rows = rows_per_rank(config, mode, world)
                if not same_json(
                    [
                        point["mode"],
                        point["bucket_cap_mb"],
                        point["rows_per_rank"],
                        point["global_rows"],
                    ],
                    [mode, cap, rows, rows * world],
                ):
                    raise DdpBucketError("a point does not follow the plan")
                buckets = _samples(
                    point["bucket_bytes"], "bucket bytes", len(point["bucket_bytes"])
                )
                if sum(buckets) != gradient or buckets != tuple(
                    ranks[0]["configurations"][pairs.index((mode, cap))]["bucket_bytes"]
                ):
                    raise DdpBucketError("ranks must share one complete bucket layout")
                for name in SERIES:
                    _samples(point[name], name, plan.timed_steps)
                _samples(
                    point["allreduce_buckets_ns"],
                    "bucket all-reduce",
                    plan.allreduce_repeats,
                )
        records = [output["correctness"] for output in ranks]
        if runs_correctness(config, world, round_index):
            if not same_json(
                launch["correctness"], check_ranks_agree(records, config, world)
            ):
                raise DdpBucketError("launch correctness is not rank 0's record")
        elif launch["correctness"] is not None or any(
            record is not None for record in records
        ):
            raise DdpBucketError("a launch ran a correctness check outside the plan")


def _summary(values: list[int]) -> dict[str, int]:
    return summarize_timings(tuple(values)).to_mapping()


def _point(config: DdpBucketConfig, launches: list, world: int, mode: str, cap: int):
    columns: dict[str, list[int]] = {
        name: []
        for name in (
            "step",
            "compute",
            "forward",
            "backward",
            "optimizer",
            "local_forward",
            "local_backward",
            "allreduce_buckets",
        )
    }
    spreads: list[int] = []
    first = None
    for launch in launches:
        if launch["world_size"] != world:
            continue
        pairs = planned_configurations(config, launch["round"])
        points = [
            output["configurations"][pairs.index((mode, cap))]
            for output in launch["ranks"]
        ]
        first = first or points[0]
        for step in range(config.scaling.timed_steps):
            steps = [
                point["forward_ns"][step]
                + point["backward_ns"][step]
                + point["optimizer_ns"][step]
                for point in points
            ]
            computes = [
                point["local_forward_ns"][step]
                + point["local_backward_ns"][step]
                + point["optimizer_ns"][step]
                for point in points
            ]
            columns["step"].append(max(steps))
            columns["compute"].append(max(computes))
            spreads.append(max(computes) - min(computes))
            for name in SERIES:
                columns[name.removesuffix("_ns")].append(
                    max(point[name][step] for point in points)
                )
        for repeat in range(config.scaling.allreduce_repeats):
            columns["allreduce_buckets"].append(
                max(point["allreduce_buckets_ns"][repeat] for point in points)
            )
    summaries = {name: _summary(values) for name, values in columns.items()}
    step = summaries["step"]["median_ns"]
    exposed = step - summaries["compute"]["median_ns"]
    return {
        "world_size": world,
        "mode": mode,
        "bucket_cap_mb": cap,
        "rows_per_rank": first["rows_per_rank"],
        "global_rows": first["global_rows"],
        "bucket_count": len(first["bucket_bytes"]),
        "bucket_bytes": list(first["bucket_bytes"]),
        **summaries,
        "exposed_communication_ns": exposed,
        "backward_communication_ns": summaries["backward"]["median_ns"]
        - summaries["local_backward"]["median_ns"],
        "hidden_communication_ns": summaries["allreduce_buckets"]["median_ns"]
        - exposed,
        "compute_spread_median_ns": nearest_rank_percentile(tuple(spreads), 50),
        "rows_per_second": first["global_rows"] * 1e9 / step,
    }


def _efficiency(config: DdpBucketConfig, points: list[dict]) -> list[dict]:
    index = {
        (point["world_size"], point["mode"], point["bucket_cap_mb"]): point
        for point in points
    }
    rows = []
    for mode in MODES:
        for cap in config.scaling.bucket_caps_mb:
            single = index[(1, mode, cap)]
            first = single["step"]["median_ns"]
            for world in config.scaling.world_sizes:
                point = index[(world, mode, cap)]
                weight = world if mode == "strong" else 1
                step = point["step"]["median_ns"]
                compute = point["compute"]["median_ns"]
                rows.append(
                    {
                        "world_size": world,
                        "mode": mode,
                        "bucket_cap_mb": cap,
                        "t1_ns": first,
                        "tn_ns": step,
                        "ideal_tn_ns": first / weight,
                        "efficiency": first / (weight * step),
                        "throughput_ratio": world * first / step
                        if mode == "weak"
                        else first / step,
                        "compute_share": weight * compute / first,
                        "communication_share": weight
                        * point["exposed_communication_ns"]
                        / first,
                        "compute_inflation": weight
                        * compute
                        / single["compute"]["median_ns"],
                    }
                )
    return rows


def _allreduce(config: DdpBucketConfig, launches: list) -> list[dict]:
    rows = []
    for world in config.scaling.world_sizes:
        samples = [
            max(output["allreduce_full_ns"][repeat] for output in launch["ranks"])
            for launch in launches
            if launch["world_size"] == world
            for repeat in range(config.scaling.allreduce_repeats)
        ]
        summary = _summary(samples)
        gradient = launches[0]["ranks"][0]["gradient_bytes"]
        rows.append(
            {
                "world_size": world,
                "gradient_bytes": gradient,
                **summary,
                "gb_per_second": gradient / summary["median_ns"],
            }
        )
    return rows


def derive_scaling(config: DdpBucketConfig, launches: object) -> dict[str, object]:
    """Validate the raw launches, then derive every point, ratio and summary."""

    validate_launches(config, launches)
    points = [
        _point(config, launches, world, mode, cap)
        for world in config.scaling.world_sizes
        for mode in MODES
        for cap in config.scaling.bucket_caps_mb
    ]
    efficiency = _efficiency(config, points)
    loads = [
        value
        for launch in launches
        for key in ("load_average_before", "load_average_after")
        for value in launch[key][:1]
    ]
    largest = config.scaling.world_sizes[-1]
    return {
        "points": points,
        "allreduce_full": _allreduce(config, launches),
        "efficiency": efficiency,
        "correctness": [
            dict(launch["correctness"]) for launch in launches if launch["correctness"]
        ],
        "summary": {
            "launches": len(launches),
            "one_minute_load_min": min(loads),
            "one_minute_load_max": max(loads),
            "largest_world_size": largest,
            "efficiency_at_largest": {
                mode: {
                    str(row["bucket_cap_mb"]): row["efficiency"]
                    for row in efficiency
                    if row["mode"] == mode and row["world_size"] == largest
                }
                for mode in MODES
            },
        },
    }
