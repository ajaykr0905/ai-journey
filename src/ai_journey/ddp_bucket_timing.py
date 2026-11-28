"""Time DDP steps, local steps and all-reduce alone on one gloo rank.

For one mode and one cap a rank wraps a fresh copy of the seeded model in
DDP, runs the warmup steps (the second one rebuilds the buckets), then
alternates two kinds of timed step on the same batch, each after a barrier
so that all ranks compute at the same time:

1. a DDP step: forward, backward with the bucketed all-reduce, SGD update;
2. a local step under ``no_sync``: forward and backward with no
   communication, and no update, so the replicas stay equal.

The wrapper keeps ``forward_sync_buffers=False``. By default DDP broadcasts
its module buffers from rank 0 at the start of each forward that follows a
synced forward, so in this alternation every local step would hold a
broadcast and the later DDP steps none. The only buffers are the GPT-2
causal masks, which every rank builds alike and no step changes.

Then it times the all-reduce of this layout's bucket buffers alone, issued
in bucket order and awaited together, with no compute beside it. Every
duration comes from ``time.perf_counter_ns`` on this host and holds its
CPU contention: all ranks share the host's cores with each other and with
any other load.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable

import torch
import torch.distributed as dist

from .ddp_bucket_analysis import SERIES
from .ddp_bucket_config import DdpBucketConfig, rows_per_rank
from .ddp_bucket_steps import global_tokens, language_loss, rank_tokens, sgd
from .ddp_contracts import Topology


def time_allreduce(
    tensors: list[torch.Tensor], repeats: int, clock: Callable[[], int]
) -> list[int]:
    """Durations of all-reducing ``tensors`` alone, after one untimed call."""

    for tensor in tensors:
        dist.all_reduce(tensor)
    samples = []
    for _ in range(repeats):
        dist.barrier()
        started = clock()
        works = [dist.all_reduce(tensor, async_op=True) for tensor in tensors]
        for work in works:
            work.wait()
        samples.append(clock() - started)
    return samples


def time_configuration(
    base,
    config: DdpBucketConfig,
    topology: Topology,
    *,
    mode: str,
    cap: int,
    clock: Callable[[], int] = time.perf_counter_ns,
) -> dict[str, object]:
    """Warm up, then time one (mode, cap) point; return raw per-step samples."""

    from torch.nn.parallel import DistributedDataParallel

    plan = config.scaling
    rows = rows_per_rank(config, mode, topology.world_size) * topology.world_size
    model = copy.deepcopy(base)
    # The causal masks never change, so no forward broadcasts them. With the
    # default, each local step under no_sync would hold that collective.
    ddp = DistributedDataParallel(model, bucket_cap_mb=cap, forward_sync_buffers=False)
    optimizer = sgd(model, plan.learning_rate)
    batches = [
        rank_tokens(
            global_tokens(
                config.model,
                seed=config.seed,
                step=step,
                rows=rows,
                length=plan.sequence_length,
            ),
            topology,
            seed=config.seed,
            step=step,
        )
        for step in range(plan.warmup_steps + plan.timed_steps)
    ]
    for inputs, targets in batches[: plan.warmup_steps]:
        language_loss(ddp, inputs, targets).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    samples: dict[str, list[int]] = {name: [] for name in SERIES}
    for inputs, targets in batches[plan.warmup_steps :]:
        dist.barrier()
        started = clock()
        loss = language_loss(ddp, inputs, targets)
        forward = clock()
        loss.backward()
        backward = clock()
        optimizer.step()
        stepped = clock()
        optimizer.zero_grad(set_to_none=True)
        samples["forward_ns"].append(forward - started)
        samples["backward_ns"].append(backward - forward)
        samples["optimizer_ns"].append(stepped - backward)
        dist.barrier()
        with ddp.no_sync():
            started = clock()
            loss = language_loss(ddp, inputs, targets)
            forward = clock()
            loss.backward()
            backward = clock()
        optimizer.zero_grad(set_to_none=True)
        samples["local_forward_ns"].append(forward - started)
        samples["local_backward_ns"].append(backward - forward)
    buffers = [
        torch.zeros_like(bucket.buffer())
        for bucket in ddp.reducer._get_zeros_like_grad_buckets()
    ]
    bucket_bytes = [buffer.numel() * buffer.element_size() for buffer in buffers]
    allreduce = time_allreduce(buffers, plan.allreduce_repeats, clock)
    del ddp, optimizer, model
    return {
        "mode": mode,
        "bucket_cap_mb": cap,
        "rows_per_rank": rows // topology.world_size,
        "global_rows": rows,
        "bucket_bytes": bucket_bytes,
        **samples,
        "allreduce_buckets_ns": allreduce,
    }
