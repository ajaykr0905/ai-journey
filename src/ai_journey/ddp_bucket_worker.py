"""One scaling rank of the Day 84 sweep, and the parent loop over rounds.

A launch runs one world size for one round: every rank builds the seeded
GPT-2 model, runs the untimed correctness check first when the launch is in
round 0 and the plan names its world size, times every (mode, cap) point in
the round's rotated order, then times one all-reduce of the full gradient
alone. The parent runs the world sizes in a rotated order in every round,
reads the load averages around each launch and refuses any launch whose
ranks disagree on what they ran. The whole sweep shares one deadline.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from .ddp_bucket_config import DdpBucketConfig, config_from_mapping
from .ddp_bucket_models import parameter_specs
from .ddp_bucket_sim import DdpBucketError
from .ddp_launch import WorkerTimeout

WORKER = "ai_journey.ddp_bucket_worker"


def planned_world_order(config: DdpBucketConfig, round_index: int) -> list[int]:
    """World sizes rotated by round, so no size always runs first or last."""

    worlds = list(config.scaling.world_sizes)
    shift = round_index % len(worlds)
    return worlds[shift:] + worlds[:shift]


def _rank_run(
    config: DdpBucketConfig, topology, round_index: int, correctness: bool
) -> dict:
    import torch

    from .ddp_bucket_correctness import check_correctness
    from .ddp_bucket_models import build_model
    from .ddp_bucket_timing import planned_configurations, time_allreduce
    from .ddp_bucket_timing import time_configuration

    base = build_model("gpt2", config.model, seed=config.seed)
    checked = check_correctness(base, config, topology) if correctness else None
    configurations = [
        time_configuration(base, config, topology, mode=mode, cap=cap)
        for mode, cap in planned_configurations(config, round_index)
    ]
    numel = sum(value.numel() for value in base.parameters())
    full = time_allreduce(
        [torch.zeros(numel, dtype=torch.float32)],
        config.scaling.allreduce_repeats,
        time.perf_counter_ns,
    )
    return {
        "correctness": checked,
        "configurations": configurations,
        "gradient_bytes": 4 * numel,
        "allreduce_full_ns": full,
        "torch_threads": torch.get_num_threads(),
    }


def main(argv: list[str] | None = None) -> int:
    """One scaling rank, launched only by ``ddp_bucket_launch``."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--correctness", action="store_true")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--rendezvous", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = config_from_mapping(json.loads(args.config_json))

    import torch

    from .ddp_contracts import Topology
    from .ddp_runtime import process_group

    torch.set_num_threads(1)
    topology = Topology(args.rank, args.world_size, args.rank)
    with process_group(topology, rendezvous=args.rendezvous, timeout_seconds=120):
        result = _rank_run(config, topology, args.round, args.correctness)
    args.output.write_text(
        json.dumps(
            {
                "rank": args.rank,
                "world_size": args.world_size,
                "round": args.round,
                "torch_version": torch.__version__,
                **result,
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return 0


def runs_correctness(config: DdpBucketConfig, world_size: int, round_index: int):
    """Correctness runs once for each named world size, before round 0 timing."""

    return round_index == 0 and world_size in config.correctness.world_sizes


def _check_launch(
    config: DdpBucketConfig, ranks: list[dict], world_size: int, round_index: int
) -> dict[str, object] | None:
    from .ddp_bucket_correctness import check_ranks_agree
    from .ddp_bucket_timing import planned_configurations

    planned = planned_configurations(config, round_index)
    gradient_bytes = sum(spec.nbytes for spec in parameter_specs("gpt2", config.model))
    for rank, output in enumerate(ranks):
        if (
            output.get("rank") != rank
            or output.get("world_size") != world_size
            or output.get("round") != round_index
            or output.get("gradient_bytes") != gradient_bytes
            or output.get("torch_threads") != 1
        ):
            raise DdpBucketError("a scaling rank did not report the planned launch")
        points = output.get("configurations")
        if (
            type(points) is not list
            or [(point.get("mode"), point.get("bucket_cap_mb")) for point in points]
            != planned
        ):
            raise DdpBucketError("a scaling rank ran points out of plan order")
        if [point["bucket_bytes"] for point in points] != [
            point["bucket_bytes"] for point in ranks[0]["configurations"]
        ]:
            raise DdpBucketError("scaling ranks built different bucket layouts")
    records = [output.get("correctness") for output in ranks]
    if not runs_correctness(config, world_size, round_index):
        if any(record is not None for record in records):
            raise DdpBucketError("a launch ran a correctness check outside the plan")
        return None
    return check_ranks_agree(records, config, world_size)


def run_scaling(
    config: DdpBucketConfig,
    *,
    load_average: Callable[[], tuple[float, float, float]] = os.getloadavg,
) -> list[dict[str, object]]:
    """Run every round and world size under one deadline; return each launch."""

    from .ddp_bucket_launch import launch_ranks
    from .memory_access_plan import canonical_json_bytes

    planned = canonical_json_bytes(config.to_mapping()).decode("ascii")
    deadline = time.monotonic() + config.scaling.max_runtime_seconds
    launches = []
    for round_index in range(config.scaling.rounds):
        for world_size in planned_world_order(config, round_index):
            remaining = int(deadline - time.monotonic())
            if remaining < 1:
                raise WorkerTimeout("the scaling sweep passed its deadline")
            before = list(load_average())
            arguments = ["--config-json", planned, "--round", str(round_index)]
            if runs_correctness(config, world_size, round_index):
                arguments.append("--correctness")
            ranks = launch_ranks(
                WORKER,
                arguments,
                world_size=world_size,
                timeout_seconds=remaining,
            )
            after = list(load_average())
            launches.append(
                {
                    "round": round_index,
                    "world_size": world_size,
                    "load_average_before": before,
                    "load_average_after": after,
                    "correctness": _check_launch(
                        config, ranks, world_size, round_index
                    ),
                    "ranks": ranks,
                }
            )
    return launches


if __name__ == "__main__":
    raise SystemExit(main())
