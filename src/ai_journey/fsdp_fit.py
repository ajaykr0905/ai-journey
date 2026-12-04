"""Where DDP, FSDP and RPC fit: reading notes and the declared rules for each row.

The Day 84 talks cover DDP, FSDP and RPC. This module does not quote the
talks, because the learner has not watched them yet. It writes each row as
a reading note on the topic and decides it with a declared rule from a
public PyTorch page:

- DDP: "if your model fits in a single GPU". The rule compares the DDP
  model states of one replica, 16 bytes per parameter, with the declared
  device memory.
- FSDP: "when your model cannot fit on one GPU". The rule finds the
  smallest declared world size at which the FULL_SHARD model states fit.
- RPC: the RPC page names training of models split across several machines
  and parameter-server training. That is a property of the program, not of
  its bytes, so the memory model never selects RPC.

The rules use bytes of model states only. No row states a speed, and a size
whose model states fit may still not fit when activations are added.
"""

from __future__ import annotations

from .fsdp_config import FIT_APPROACHES, STRATEGIES, FsdpConfig
from .fsdp_memory import rank_states

LABEL = "declared_rules_not_a_measurement"
BOUNDARY = (
    "The rules compare model states with the declared device memory. "
    "Activations, buffers and fragmentation are not in the comparison, so a "
    "fit is a necessary condition only. No row makes a speed claim."
)
_NOTES = {
    "DDP": {
        "each_rank_holds": (
            "a full replica: parameters, gradients and optimizer states, with "
            "all of their declared bytes for each parameter"
        ),
        "communication": (
            "one all-reduce of the gradients per step, issued bucket by bucket "
            "while the backward pass runs"
        ),
        "fits_when": "the model states of one replica fit in the memory of one device",
        "decided_by": "the ddp row of the memory model against the device memory",
    },
    "FSDP": {
        "each_rank_holds": (
            "1/N of the sharded families; SHARD_GRAD_OP keeps whole parameters "
            "from the forward pass to the end of the backward pass"
        ),
        "communication": (
            "all-gathers of parameters before use and reduce-scatters of gradients"
        ),
        "fits_when": (
            "one replica does not fit in one device, and the sharded model states "
            "fit at a declared world size"
        ),
        "decided_by": (
            "the zero-3 row of the memory model at the declared world sizes"
        ),
    },
    "RPC": {
        "each_rank_holds": (
            "what the program places on each worker: remote modules, "
            "parameter-server state and the owners of remote references"
        ),
        "communication": (
            "remote calls between named workers and distributed autograd, "
            "not data-parallel collectives"
        ),
        "fits_when": (
            "the program is not one replicated data-parallel program: a "
            "parameter server, or one model split across several machines"
        ),
        "decided_by": (
            "the structure of the program; the memory model cannot select RPC"
        ),
    },
}


def approach_rows(config: FsdpConfig) -> list[dict[str, object]]:
    """Return the three rows of the table, each with its declared rule."""

    if type(config) is not FsdpConfig:
        raise TypeError("config must be FsdpConfig")
    return [
        {
            "approach": approach,
            **_NOTES[approach],
            "rule": config.fit.rule(approach).to_mapping(),
        }
        for approach in FIT_APPROACHES
    ]


def smallest_world(config: FsdpConfig, strategy: str, parameters: int) -> int | None:
    """Return the smallest declared world size whose largest rank fits, or None."""

    capacity = config.fit.device_memory.value
    for world_size in config.world_sizes:
        if (
            rank_states(config, strategy, parameters, world_size).padded_bytes
            <= capacity
        ):
            return world_size
    return None


def size_decisions(config: FsdpConfig) -> list[dict[str, object]]:
    """Apply the DDP and FSDP rules to every declared model size."""

    if type(config) is not FsdpConfig:
        raise TypeError("config must be FsdpConfig")
    capacity = config.fit.device_memory.value
    rows = []
    for size in config.model_sizes:
        replica = rank_states(config, "ddp", size.parameters, 1).padded_bytes
        smallest = {
            strategy: smallest_world(config, strategy, size.parameters)
            for strategy in STRATEGIES[1:]
        }
        if replica <= capacity:
            decision = "DDP"
        elif smallest["zero-3"] is not None:
            decision = "FSDP"
        else:
            decision = "none"
        rows.append(
            {
                "label": size.label,
                "parameters": size.parameters,
                "replica_bytes": replica,
                "device_memory_bytes": capacity,
                "replica_fits": replica <= capacity,
                "smallest_world_size": smallest,
                "decision": decision,
                "rpc_selected": False,
            }
        )
    return rows


def fit_section(config: FsdpConfig) -> dict[str, object]:
    """Return the table, the decision for each size and the cited notes."""

    return {
        "label": LABEL,
        "boundary": BOUNDARY,
        "device": {
            "label": config.fit.device_label,
            "bytes": config.fit.device_memory.value,
        },
        "rows": approach_rows(config),
        "decisions": size_decisions(config),
        "notes": [
            {"topic": topic, **citation.to_mapping()}
            for topic, citation in config.fit.notes
        ],
    }
