"""Sealed report of the Day 83 collective lab: simulation, cost model and table.

``build_report`` runs the ring, the tree and the double tree for every rank
count from 2 to 16 and every declared buffer length on seeded int64 inputs,
checks each run against ``numpy.sum``, and records each schedule's counts
next to the closed forms of ``collective_cost``. It adds three worked
examples step by step, the shapes and node sets of NCCL's two trees, the
bandwidth coefficients and crossovers, the busbw factor read off the ring,
and the prediction table of the declared topology model.

Everything in a report follows from the config, so two builds give the same
bytes. The report holds no host name, clock or time: nothing here was timed.
``seal_report`` adds a SHA-256 over the canonical JSON of the other fields.
The seal detects drift. It is not a signature, and it proves nothing about
NCCL, a GPU, NVLink or InfiniBand.
"""

from __future__ import annotations

from collections.abc import Mapping

from .collective_config import CollectiveModelConfig
from .collective_cost import (
    ALGORITHMS,
    TREE_ALGORITHMS,
    AlphaBeta,
    bandwidth_coefficient,
    cost_counts,
    crossover,
    fanout_sum,
    latency_steps,
)
from .collective_double_tree import (
    double_tree_schedule,
    nccl_double_tree,
    tree_roles,
)
from .collective_metrics import busbw_factor, ring_send_factor
from .collective_ring import ring_schedule
from .collective_schedule import CollectiveError, Schedule, check_allreduce
from .collective_topology import placement, prediction_mapping
from .collective_tree import nccl_btree, tree_schedule
from .kernel_launch_io import canonical_sha256
from .matmul_model_traffic import ratio_mapping

SCHEMA_VERSION = 1
REPORT_KIND = "collective_allreduce_model"
DIGEST_FIELD = "report_sha256"
SEED = 83
RANKS = tuple(range(2, 17))
ELEMENTS = (1, 3, 7, 16, 31, 64, 97)
EXAMPLE_RANKS = 4
EXAMPLE_ELEMENTS = 10
METRIC_MULTIPLE = 12
BUILDERS = {
    "ring": ring_schedule,
    "tree": tree_schedule,
    "double_tree": double_tree_schedule,
}
STEP_RULE = (
    "Every transfer of a step starts at once and reads its source as the "
    "source held it at the start of the step. reduce adds the chunk into the "
    "same range of the receiver; copy writes it over that range."
)
COST_RULE = (
    "A step takes alpha + beta x the largest byte count that one rank sends "
    "or receives in it. time = steps x alpha + critical path bytes x beta."
)
DATA_RULE = (
    "Inputs are int64 values in [-2**20, 2**20) from "
    "numpy.random.default_rng([seed, n, S]). Every rank must end with "
    "numpy.sum of the inputs, and the input of every rank must enter every "
    "result exactly once."
)
PLACEMENT_RULE = (
    "One node: alpha is the NVLink step latency and beta is 1 / (links x link "
    "rate in one direction). N >= 2 nodes: alpha is the network step latency "
    "and beta is 1 / min(NVLink rate, ports x port rate / 8), as if every step "
    "crossed the network."
)
BUSBW_RULE = (
    "algbw = S / t and busbw = algbw x 2(n - 1) / n, with 1 GB = 10**9 bytes, "
    "as nccl-tests AllReduceGetBw computes them."
)
_STATEMENT = (
    "A NumPy step simulator ran every schedule on int64 buffers on the CPU of "
    "this host and checked it against numpy.sum. Every time, algbw and busbw "
    "of the prediction table comes from the alpha-beta model and the declared "
    "inputs. No NCCL, GPU, NVLink, NVSwitch or InfiniBand link took part, and "
    "nothing was timed."
)
EVIDENCE_BOUNDARY: Mapping[str, object] = {
    "simulated_on_cpu": True,
    "nccl_used": False,
    "gpu_used": False,
    "nvlink_used": False,
    "nvswitch_used": False,
    "infiniband_used": False,
    "multi_node": False,
    "timed": False,
    "prediction_is_model": True,
    "statement": _STATEMENT,
}


class CollectiveCheckError(CollectiveError):
    """Raised when a simulated run of a build does not match ``numpy.sum``."""


def rule_mapping() -> dict[str, str]:
    """Return the stated rules that every section of a report follows."""

    return {
        "step": STEP_RULE,
        "cost": COST_RULE,
        "data": DATA_RULE,
        "placement": PLACEMENT_RULE,
        "busbw": BUSBW_RULE,
    }


def case_mapping(schedule: Schedule, seed: int) -> dict[str, object]:
    """Run one schedule, check it, and record its counts beside the closed form."""

    check = check_allreduce(schedule, seed)
    formula = cost_counts(
        schedule.algorithm, schedule.ranks, schedule.elements, schedule.element_bytes
    )
    return {
        "algorithm": schedule.algorithm,
        "ranks": schedule.ranks,
        "elements": schedule.elements,
        "counts": schedule.counts().to_mapping(),
        "formula": {"steps": formula.steps, "critical_bytes": formula.critical_bytes},
        "check": {
            "input_sha256": check.input_sha256,
            "sum_sha256": check.sum_sha256,
            "ranks_matching_sum": check.ranks_matching_sum,
            "contributions_exact": check.contributions_exact,
        },
    }


def simulation_mapping(element_bytes: int) -> dict[str, object]:
    """Run every algorithm, rank count and buffer length of the grid."""

    cases = [
        case_mapping(BUILDERS[algorithm](ranks, elements, element_bytes), SEED)
        for algorithm in ALGORITHMS
        for ranks in RANKS
        for elements in ELEMENTS
    ]
    for case in cases:
        if (
            case["check"]["ranks_matching_sum"] != case["ranks"]
            or not (case["check"]["contributions_exact"])
        ):
            raise CollectiveCheckError(
                f"{case['algorithm']} n={case['ranks']} S={case['elements']} "
                "did not match numpy.sum"
            )
    return {
        "seed": SEED,
        "element_bytes": element_bytes,
        "ranks": list(RANKS),
        "elements": list(ELEMENTS),
        "cases": cases,
    }


def example_mapping(algorithm: str, element_bytes: int) -> dict[str, object]:
    """Return one small schedule step by step, for the guide's worked example."""

    schedule = BUILDERS[algorithm](EXAMPLE_RANKS, EXAMPLE_ELEMENTS, element_bytes)
    if algorithm == "ring":
        trees = []
    elif algorithm == "tree":
        trees = [nccl_btree(EXAMPLE_RANKS).to_mapping()]
    else:
        trees = [tree.to_mapping() for tree in nccl_double_tree(EXAMPLE_RANKS)]
    return {
        "algorithm": algorithm,
        "ranks": EXAMPLE_RANKS,
        "elements": EXAMPLE_ELEMENTS,
        "element_bytes": element_bytes,
        "chunks": [chunk.to_mapping() for chunk in schedule.chunks],
        "trees": trees,
        "steps": schedule.steps_mapping(),
        "counts": schedule.counts().to_mapping(),
    }


def trees_mapping() -> list[dict[str, object]]:
    """Return NCCL's two trees, their node sets and F(n) for each rank count."""

    rows = []
    for ranks in RANKS:
        first, second = nccl_double_tree(ranks)
        rows.append(
            {
                "ranks": ranks,
                "first": first.to_mapping(),
                "second": second.to_mapping(),
                "roles": tree_roles(ranks).to_mapping(),
                "fanout_sum": fanout_sum(ranks),
            }
        )
    return rows


def cost_mapping(config: CollectiveModelConfig) -> dict[str, object]:
    """Return the alpha and beta coefficients and the one-node crossovers."""

    rows = [
        {
            "ranks": ranks,
            "algorithm": algorithm,
            "latency_steps": latency_steps(algorithm, ranks),
            "bandwidth_coefficient": ratio_mapping(
                bandwidth_coefficient(algorithm, ranks)
            ),
        }
        for ranks in RANKS
        for algorithm in ALGORITHMS
    ]
    sweeps = []
    for system in config.systems:
        model: AlphaBeta = placement(system, config.latency, 1).model
        sweeps.append(
            {
                "system": system.key,
                **model.to_mapping(),
                "crossovers": [
                    crossover(ranks, model, tree).to_mapping()
                    for ranks in RANKS
                    for tree in TREE_ALGORITHMS
                ],
            }
        )
    return {"rows": rows, "nvlink_sweeps": sweeps}


def metrics_mapping(element_bytes: int) -> list[dict[str, object]]:
    """Return the busbw factor and the share that a ring rank sends, per n."""

    return [
        {
            "ranks": ranks,
            "elements": METRIC_MULTIPLE * ranks,
            "busbw_factor": ratio_mapping(busbw_factor(ranks)),
            "ring_send_factor": ratio_mapping(
                ring_send_factor(
                    ring_schedule(ranks, METRIC_MULTIPLE * ranks, element_bytes)
                )
            ),
        }
        for ranks in RANKS
    ]


def summarize(
    simulation: Mapping[str, object],
    trees: list[Mapping[str, object]],
    prediction: Mapping[str, object],
) -> dict[str, object]:
    """Count the checks that passed and the algorithm that wins each extreme."""

    cases = simulation["cases"]
    placements = prediction["placements"]
    smallest = [row["messages"][0]["fastest"] for row in placements]
    largest = [row["messages"][-1]["fastest"] for row in placements]
    return {
        "simulated_cases": len(cases),
        "cases_matching_numpy_sum": sum(
            case["check"]["ranks_matching_sum"] == case["ranks"]
            and case["check"]["contributions_exact"]
            for case in cases
        ),
        "cases_matching_formula": sum(
            case["formula"]["steps"] == case["counts"]["steps"]
            and case["formula"]["critical_bytes"] == case["counts"]["critical_bytes"]
            for case in cases
        ),
        "ranks_where_no_rank_is_a_node_in_both_trees": [
            row["ranks"] for row in trees if row["roles"]["blog_statement_holds"]
        ],
        "ranks_where_a_rank_is_a_node_in_both_trees": [
            row["ranks"] for row in trees if not row["roles"]["blog_statement_holds"]
        ],
        "placements": len(placements),
        "predictions": sum(
            len(message["algorithms"])
            for row in placements
            for message in row["messages"]
        ),
        "fastest_at_smallest_message": {
            algorithm: smallest.count(algorithm) for algorithm in ALGORITHMS
        },
        "fastest_at_largest_message": {
            algorithm: largest.count(algorithm) for algorithm in ALGORITHMS
        },
    }


def build_report(config: CollectiveModelConfig) -> dict[str, object]:
    """Simulate, model and tabulate everything that one config fixes."""

    if type(config) is not CollectiveModelConfig:
        raise TypeError("config must be CollectiveModelConfig")
    simulation = simulation_mapping(config.element_bytes)
    trees = trees_mapping()
    prediction = prediction_mapping(config)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "config": config.to_mapping(),
        "config_sha256": canonical_sha256(config.to_mapping()),
        "rules": rule_mapping(),
        "simulation": simulation,
        "examples": [
            example_mapping(algorithm, config.element_bytes) for algorithm in ALGORITHMS
        ],
        "trees": trees,
        "cost": cost_mapping(config),
        "metrics": metrics_mapping(config.element_bytes),
        "prediction": prediction,
        "summary": summarize(simulation, trees, prediction),
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
    }


def report_digest(report: Mapping[str, object]) -> str:
    """Return the SHA-256 of the canonical report without its digest field."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    return canonical_sha256(
        {key: value for key, value in report.items() if key != DIGEST_FIELD}
    )


def seal_report(report: Mapping[str, object]) -> dict[str, object]:
    """Return a copy of an unsealed report with its SHA-256 digest added."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    if DIGEST_FIELD in report:
        raise CollectiveError("report is already sealed")
    return {**report, DIGEST_FIELD: report_digest(report)}
