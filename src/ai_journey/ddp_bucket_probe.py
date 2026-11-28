"""Read the bucket layout that real DDP builds on CPU with gloo, on every rank.

For each model, cap and ``find_unused_parameters`` setting a rank builds the
model from the seed and records the order in which a plain backward pass
(no DDP) makes the gradients ready, through post-accumulate-grad hooks.
Then it wraps the model in ``DistributedDataParallel`` and reads the layout
twice, after construction and after the configured iterations, from two
places: the reducer's bucket views (``reducer._get_zeros_like_grad_buckets``,
mapped to registration indices by tensor identity) and the logger
(``_get_ddp_logging_data``: ``bucket_sizes``, ``rebuilt_bucket_sizes``,
``rebuilt_per_bucket_param_indices`` and
``prev_iteration_grad_ready_order_indices``). The simulator never sees these
readings before it predicts; ``ddp_bucket_check`` compares them.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .ddp_bucket_config import DdpBucketConfig, config_from_mapping
from .ddp_bucket_models import MODEL_NAMES, build_model, example_loss
from .ddp_bucket_sim import DdpBucketError, ParameterSpec

UNMODELED_ENVIRONMENT = "DDP_SET_LAST_BUCKET_CAP"


def dtype_name(tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def autograd_ready_order(model, loss) -> tuple[int, ...]:
    """Order in which one plain backward pass makes each gradient ready.

    DDP's reducer hooks the same gradient accumulators, so this order is a
    prediction of the rebuild order made without DDP.
    """

    parameters = [value for _, value in model.named_parameters()]
    order: list[int] = []
    handles = [
        value.register_post_accumulate_grad_hook(
            lambda _value, index=index: order.append(index)
        )
        for index, value in enumerate(parameters)
    ]
    try:
        loss().backward()
    finally:
        for handle in handles:
            handle.remove()
    model.zero_grad(set_to_none=True)
    return tuple(order)


def reducer_buckets(ddp, index_of: dict[int, int]) -> list[dict[str, object]]:
    """The reducer's buckets as registration indices, bytes and dtype."""

    records = []
    for bucket in ddp.reducer._get_zeros_like_grad_buckets():
        buffer = bucket.buffer()
        records.append(
            {
                "index": bucket.index(),
                "parameters": [index_of[id(value)] for value in bucket.parameters()],
                "size_bytes": buffer.numel() * buffer.element_size(),
                "dtype": dtype_name(buffer),
            }
        )
    return records


def _integers(text: object, separator: str) -> list[int]:
    if type(text) is not str or not text.strip():
        raise DdpBucketError("a logged bucket field is missing or empty")
    return [int(item) for item in text.split(separator)]


def logged_layout(data: dict) -> dict[str, object]:
    """Parse the logger's bucket strings into integer lists."""

    rebuilt = int(data.get("has_rebuilt_buckets", 0)) == 1
    return {
        "bucket_cap_bytes": int(data["bucket_cap_bytes"]),
        "bucket_sizes": _integers(data["bucket_sizes"], ","),
        "has_rebuilt_buckets": rebuilt,
        "rebuilt_bucket_sizes": _integers(data["rebuilt_bucket_sizes"], ",")
        if rebuilt
        else None,
        "rebuilt_per_bucket_param_indices": [
            _integers(group, " ")
            for group in data["rebuilt_per_bucket_param_indices"].split(", ")
        ]
        if rebuilt
        else None,
        "ready_order": _integers(data["prev_iteration_grad_ready_order_indices"], ","),
    }


def probe_case(
    config: DdpBucketConfig, name: str, cap: int | None, search: bool
) -> dict[str, object]:
    """Build, wrap and run one model; return what DDP built, read two ways."""

    from torch.nn.parallel import DistributedDataParallel

    model = build_model(name, config.model, seed=config.seed)
    named = list(model.named_parameters())
    index_of = {id(value): index for index, (_, value) in enumerate(named)}
    parameters = [
        ParameterSpec(key, value.numel(), dtype_name(value), value.device.type)
        for key, value in named
    ]
    ready = autograd_ready_order(
        model,
        lambda: example_loss(name, model, config.model, seed=config.seed, step=0),
    )
    ddp = DistributedDataParallel(
        model, bucket_cap_mb=cap, find_unused_parameters=search
    )
    construction = reducer_buckets(ddp, index_of)
    construction_logged = _integers(ddp._get_ddp_logging_data()["bucket_sizes"], ",")
    for step in range(config.check.iterations):
        example_loss(
            name, ddp, config.model, seed=config.seed, step=step + 1
        ).backward()
    final = reducer_buckets(ddp, index_of)
    logged = logged_layout(ddp._get_ddp_logging_data())
    del ddp
    return {
        "model": name,
        "bucket_cap_mb": cap,
        "find_unused_parameters": search,
        "parameters": [spec.to_mapping() for spec in parameters],
        "autograd_ready_order": list(ready),
        "construction": construction,
        "construction_logged_sizes": construction_logged,
        "final": final,
        "logged": logged,
    }


def probe_cases(config: DdpBucketConfig) -> list[dict[str, object]]:
    """Every (model, cap, search) case in a fixed order on this rank."""

    return [
        probe_case(config, name, cap, search)
        for name in MODEL_NAMES
        for cap in config.check.bucket_caps_mb
        for search in (False, True)
    ]


def run_layout_check(config: DdpBucketConfig) -> dict[str, object]:
    """Launch the check ranks and require that every rank saw the same layouts.

    The rebuild broadcasts rank 0's layout, so a rank that disagrees is a
    failed run, not a second observation.
    """

    from .ddp_bucket_launch import launch_ranks
    from .memory_access_plan import canonical_json_bytes

    ranks = launch_ranks(
        "ai_journey.ddp_bucket_probe",
        ["--config-json", canonical_json_bytes(config.to_mapping()).decode("ascii")],
        world_size=config.check.world_size,
        timeout_seconds=config.check.max_runtime_seconds,
    )
    if [rank.get("rank") for rank in ranks] != list(range(len(ranks))) or any(
        rank.get("world_size") != config.check.world_size for rank in ranks
    ):
        raise DdpBucketError("check ranks did not report their own topology")
    if any(
        rank.get("cases") != ranks[0].get("cases")
        or rank.get("torch_version") != ranks[0].get("torch_version")
        for rank in ranks
    ):
        raise DdpBucketError("check ranks saw different bucket layouts")
    return {
        "world_size": config.check.world_size,
        "torch_version": ranks[0]["torch_version"],
        "cases": ranks[0]["cases"],
    }


def main(argv: list[str] | None = None) -> int:
    """One check rank, launched only by ``ddp_bucket_launch``."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--rendezvous", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if UNMODELED_ENVIRONMENT in os.environ:
        raise DdpBucketError(f"{UNMODELED_ENVIRONMENT} changes the rebuild order")
    config = config_from_mapping(json.loads(args.config_json))

    import torch

    from .ddp_contracts import Topology
    from .ddp_runtime import process_group

    torch.set_num_threads(1)
    topology = Topology(args.rank, args.world_size, args.rank)
    with process_group(topology, rendezvous=args.rendezvous, timeout_seconds=60):
        cases = probe_cases(config)
    args.output.write_text(
        json.dumps(
            {
                "rank": args.rank,
                "world_size": args.world_size,
                "torch_version": torch.__version__,
                "cases": cases,
            },
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
