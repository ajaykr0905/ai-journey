"""Seeded batches, the loss and the SGD step that timing and correctness share.

Every rank draws the same global token batch for a step from the seed, then
keeps its own rows with the earlier lab's sharding rule
(``ddp_data.shard_indices``: one global shuffle, rank-strided rows, no
overlap). With equal rows on each rank, DDP's mean of rank-mean losses is
the global mean, so a single process on all rows is the exact reference.
SGD without momentum keeps the update linear in the gradient, so float32
rounding in the gradient reaches the parameters without amplification.
"""

from __future__ import annotations

from hashlib import sha256

import torch

from .ddp_contracts import Topology
from .ddp_data import shard_indices
from .ddp_metrics import token_nll
from .gpt2_config import GPT2Config

STEP_SEED_STRIDE = 1_000_003


def global_tokens(
    config: GPT2Config, *, seed: int, step: int, rows: int, length: int
) -> torch.Tensor:
    """The (rows, length + 1) token ids of one global step, equal on every rank."""

    generator = torch.Generator().manual_seed(seed * STEP_SEED_STRIDE + step)
    return torch.randint(0, config.vocab_size, (rows, length + 1), generator=generator)


def rank_tokens(tokens: torch.Tensor, topology: Topology, *, seed: int, step: int):
    """This rank's rows of a global batch, as (inputs, targets)."""

    if tokens.shape[0] % topology.world_size:
        raise ValueError("global rows must divide by the world size")
    rows = shard_indices(tokens.shape[0], topology, seed=seed, epoch=step)
    local = tokens[list(rows)]
    return local[:, :-1], local[:, 1:]


def language_loss(model, inputs: torch.Tensor, targets: torch.Tensor):
    """Mean next-token loss through the earlier lab's ``token_nll``."""

    return token_nll(model(inputs), targets).mean()


def sgd(model, learning_rate: float) -> torch.optim.SGD:
    return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.0)


def parameter_fingerprint(model) -> str:
    """SHA-256 over every parameter's name, shape and float32 bytes."""

    digest = sha256()
    for name, value in model.named_parameters():
        tensor = value.detach().contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
