"""DDP on every rank against one process that trains on the same global batch.

Each rank trains two copies of the seeded model for the declared steps: the
DDP copy on its own rows with the smallest scaling cap (the most buckets),
and a plain copy on all rows of every global batch. Both use the same SGD
step, so in exact arithmetic they end equal. In float32 the rank sums and
the all-reduce sum the gradient in another order, so the check bounds the
largest parameter difference by the declared ``max_abs_error``. The DDP
replicas themselves must end bit for bit equal on every rank, and the plain
copies too, because every rank runs the same reference with one thread.
"""

from __future__ import annotations

import copy
import math
import re

from .ddp_bucket_config import DdpBucketConfig
from .ddp_bucket_sim import DdpBucketError, same_json

MAGNITUDES = ("max_abs_error", "max_abs_update", "max_abs_parameter")
FINGERPRINTS = ("initial_sha256", "ddp_sha256", "reference_sha256")
_SHA256 = re.compile(r"[0-9a-f]{64}")
FIELDS = {
    "world_size",
    "bucket_cap_mb",
    "steps",
    "global_batch",
    "rows_per_rank",
    "max_abs_error",
    "max_abs_update",
    "max_abs_parameter",
    "initial_sha256",
    "ddp_sha256",
    "reference_sha256",
}


def _max_difference(left, right) -> float:
    return max(
        (first.detach() - second.detach()).abs().max().item()
        for first, second in zip(left.parameters(), right.parameters(), strict=True)
    )


def check_correctness(base, config: DdpBucketConfig, topology) -> dict[str, object]:
    """Train both copies for the declared steps; return the largest differences.

    Torch is imported here, so the verifier can import ``check_ranks_agree``.
    """

    from torch.nn.parallel import DistributedDataParallel

    from .ddp_bucket_steps import (
        global_tokens,
        language_loss,
        parameter_fingerprint,
        rank_tokens,
        sgd,
    )

    plan = config.correctness
    cap = config.scaling.bucket_caps_mb[0]
    model = copy.deepcopy(base)
    ddp = DistributedDataParallel(model, bucket_cap_mb=cap)
    optimizer = sgd(model, config.scaling.learning_rate)
    reference = copy.deepcopy(base)
    reference_optimizer = sgd(reference, config.scaling.learning_rate)
    for step in range(plan.steps):
        tokens = global_tokens(
            config.model,
            seed=config.seed,
            step=step,
            rows=plan.global_batch,
            length=config.scaling.sequence_length,
        )
        inputs, targets = rank_tokens(tokens, topology, seed=config.seed, step=step)
        language_loss(ddp, inputs, targets).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        language_loss(reference, tokens[:, :-1], tokens[:, 1:]).backward()
        reference_optimizer.step()
        reference_optimizer.zero_grad(set_to_none=True)
    result = {
        "world_size": topology.world_size,
        "bucket_cap_mb": cap,
        "steps": plan.steps,
        "global_batch": plan.global_batch,
        "rows_per_rank": plan.global_batch // topology.world_size,
        "max_abs_error": _max_difference(model, reference),
        "max_abs_update": _max_difference(reference, base),
        "max_abs_parameter": max(
            value.detach().abs().max().item() for value in reference.parameters()
        ),
        "initial_sha256": parameter_fingerprint(base),
        "ddp_sha256": parameter_fingerprint(model),
        "reference_sha256": parameter_fingerprint(reference),
    }
    del ddp
    return result


def check_ranks_agree(
    results: list[object], config: DdpBucketConfig, world_size: int
) -> dict[str, object]:
    """Require equal replicas, equal references, the plan and the bound.

    Every rank's record must hold them, because rank 0's record, which this
    returns, then stands for the launch.
    """

    if len(results) != world_size or any(
        type(item) is not dict or set(item) != FIELDS for item in results
    ):
        raise DdpBucketError("every rank must report one correctness record")
    first = results[0]
    for name in FINGERPRINTS:
        if any(item[name] != first[name] for item in results):
            raise DdpBucketError(f"ranks disagree on {name}")
    if any(
        type(item[name]) is not str or _SHA256.fullmatch(item[name]) is None
        for item in results
        for name in FINGERPRINTS
    ):
        raise DdpBucketError("correctness fingerprints must be SHA-256 hex digests")
    if any(
        type(item[name]) is not float or not math.isfinite(item[name]) or item[name] < 0
        for item in results
        for name in MAGNITUDES
    ):
        raise DdpBucketError("correctness magnitudes must be finite nonnegative floats")
    if any(item["max_abs_error"] != first["max_abs_error"] for item in results):
        raise DdpBucketError("equal replicas must have equal errors")
    # The references are bit-equal on every rank, so their update sizes are too.
    if any(
        item[name] != first[name]
        for item in results
        for name in ("max_abs_update", "max_abs_parameter")
    ):
        raise DdpBucketError("equal references must have equal update sizes")
    # Compared as JSON, so a plan field written as 2.0 or true does not pass.
    planned = {
        "world_size": world_size,
        "bucket_cap_mb": config.scaling.bucket_caps_mb[0],
        "steps": config.correctness.steps,
        "global_batch": config.correctness.global_batch,
        "rows_per_rank": config.correctness.global_batch // world_size,
    }
    if any(
        not same_json({name: item[name] for name in planned}, planned)
        for item in results
    ):
        raise DdpBucketError("a correctness record does not follow the plan")
    if not 0.0 <= first["max_abs_error"] <= config.correctness.max_abs_error:
        raise DdpBucketError(
            f"DDP differs from one process by {first['max_abs_error']:.3e}, beyond "
            f"the declared {config.correctness.max_abs_error:.1e}"
        )
    return first
