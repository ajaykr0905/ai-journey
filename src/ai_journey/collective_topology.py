"""Predicted all-reduce time and busbw on declared NVLink and InfiniBand inputs.

This is a model. No NCCL, GPU, NVLink, NVSwitch or InfiniBand link took part,
and nothing was timed. For one system of the config, N nodes of 8 GPUs give
n = 8N ranks, and one (alpha, beta) pair prices every step of a run:

* N = 1: alpha is the declared NVLink step latency, and beta is one over the
  NVLink rate of one GPU in one direction. With NVSwitch, each GPU can use
  that rate to any other GPU of the node.
* N >= 2: alpha is the declared network step latency, and beta is the larger
  of one over the NVLink rate and one over the network rate of a node, ports
  x port rate. Thus the model lets the ports of a node share the network
  bytes of a step evenly, and it prices every step as if the step crossed
  the network. Every ring step crosses it; a tree step can stay inside the
  nodes, so the model overstates the tree time.

The steps and critical path bytes come from ``collective_cost.cost_counts``.
The tests hold those closed forms equal to the simulator's counts up to 64
ranks, the most that the simulator accepts, so the 128 ranks of 16 nodes rest
on the closed forms alone. algbw and busbw follow ``collective_metrics``, and
``crossover`` gives the size where a tree and the ring take equal time on the
same (alpha, beta).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .collective_config import CollectiveModelConfig, LatencyInputs, System
from .collective_cost import (
    ALGORITHMS,
    TREE_ALGORITHMS,
    AlphaBeta,
    cost_counts,
    crossover,
)
from .collective_metrics import algbw, busbw, gigabytes
from .collective_schedule import CollectiveError, require_int
from .matmul_model_traffic import ratio_mapping

LINKS = ("nvlink", "network")
MICROSECONDS = 10**6


@dataclass(frozen=True)
class Placement:
    """The ranks of N nodes of one system and the (alpha, beta) of each step."""

    system: str
    nodes: int
    ranks: int
    link: str
    model: AlphaBeta

    def __post_init__(self) -> None:
        require_int(self.nodes, "nodes", 1, 64)
        require_int(self.ranks, "ranks", 2, 1 << 16)
        if self.link not in LINKS:
            raise CollectiveError(f"link must be one of {LINKS}")
        if (self.link == "nvlink") != (self.nodes == 1):
            raise CollectiveError("one node uses NVLink; more nodes use the network")
        if type(self.model) is not AlphaBeta:
            raise TypeError("model must be AlphaBeta")

    def to_mapping(self) -> dict[str, object]:
        return {
            "system": self.system,
            "nodes": self.nodes,
            "ranks": self.ranks,
            "link": self.link,
            **self.model.to_mapping(),
        }


def placement(system: System, latency: LatencyInputs, nodes: int) -> Placement:
    """Return the model of one step for N nodes of one declared system."""

    if type(system) is not System or type(latency) is not LatencyInputs:
        raise TypeError("placement needs a System and LatencyInputs")
    require_int(nodes, "nodes", 1, 64)
    nvlink = system.nvlink_bytes_per_second
    if nodes == 1:
        link, micro, rate = "nvlink", latency.nvlink, nvlink
    else:
        link, micro = "network", latency.network
        rate = min(nvlink, system.node_network_bytes_per_second)
    return Placement(
        system=system.key,
        nodes=nodes,
        ranks=nodes * system.gpus_per_node,
        link=link,
        model=AlphaBeta(micro / MICROSECONDS, 1 / rate),
    )


@dataclass(frozen=True)
class Prediction:
    """The modeled time, algbw and busbw of one algorithm for one message."""

    placement: Placement
    message_bytes: int
    algorithm: str
    steps: int
    critical_bytes: int
    seconds: Fraction

    @property
    def algbw(self) -> Fraction:
        return algbw(self.message_bytes, self.seconds)

    @property
    def busbw(self) -> Fraction:
        return busbw(self.message_bytes, self.seconds, self.placement.ranks)

    def to_mapping(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "steps": self.steps,
            "critical_bytes": self.critical_bytes,
            "time_microseconds": ratio_mapping(self.seconds * MICROSECONDS),
            "algbw_gb_per_second": ratio_mapping(gigabytes(self.algbw)),
            "busbw_gb_per_second": ratio_mapping(gigabytes(self.busbw)),
        }


def predict_message(
    where: Placement, message_bytes: int, element_bytes: int
) -> tuple[Prediction, ...]:
    """Return one prediction per algorithm, in ``ALGORITHMS`` order."""

    if type(where) is not Placement:
        raise TypeError("where must be Placement")
    require_int(element_bytes, "element_bytes", 1, 16)
    require_int(message_bytes, "message_bytes", element_bytes, 1 << 30)
    if message_bytes % element_bytes:
        raise CollectiveError("a message must hold whole elements")
    elements = message_bytes // element_bytes
    predictions = []
    for algorithm in ALGORITHMS:
        counts = cost_counts(algorithm, where.ranks, elements, element_bytes)
        predictions.append(
            Prediction(
                placement=where,
                message_bytes=message_bytes,
                algorithm=algorithm,
                steps=counts.steps,
                critical_bytes=counts.critical_bytes,
                seconds=counts.seconds(where.model),
            )
        )
    return tuple(predictions)


def fastest(predictions: tuple[Prediction, ...]) -> Prediction:
    """Return the prediction with the least time; a tie goes to the earlier one."""

    return min(predictions, key=lambda item: item.seconds)


def placements(config: CollectiveModelConfig) -> tuple[Placement, ...]:
    """Return every system and node count of the config, in config order."""

    if type(config) is not CollectiveModelConfig:
        raise TypeError("config must be CollectiveModelConfig")
    return tuple(
        placement(system, config.latency, nodes)
        for system in config.systems
        for nodes in config.node_counts
    )


def prediction_mapping(config: CollectiveModelConfig) -> dict[str, object]:
    """Return the full table: every placement, message size and algorithm."""

    rows = []
    for where in placements(config):
        crossings = [
            crossover(where.ranks, where.model, tree) for tree in TREE_ALGORITHMS
        ]
        sizes = []
        for size in config.message_bytes:
            predictions = predict_message(where, size, config.element_bytes)
            sizes.append(
                {
                    "message_bytes": size,
                    "fastest": fastest(predictions).algorithm,
                    "algorithms": [item.to_mapping() for item in predictions],
                }
            )
        rows.append(
            {
                **where.to_mapping(),
                "crossovers": [item.to_mapping() for item in crossings],
                "messages": sizes,
            }
        )
    return {"model": True, "measured": False, "placements": rows}
