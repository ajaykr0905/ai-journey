"""Sealed report of the Day 86 lab: block manager runs and the waste model.

``build_report`` replays the six worked examples on the block manager, runs
the FCFS scheduler on the declared OPT-13B pool (983 blocks of 16 slots in
12 GiB) with the first 96 ShareGPT and the first 512 Alpaca synthetic
requests, all at step 0, once with swaps and once with recomputes, and
records the derivation, the length sets, the waste table and Figure 3. A run
records its number of requests, so a config that draws fewer requests than a
run needs gives no report.

Everything in a report follows from the config, so two builds give the same
bytes. A report holds no host name, clock or time: nothing here was timed.
``seal_report`` adds a SHA-256 over the canonical JSON of the other fields.
The seal detects drift. It is not a signature, and it proves nothing about
vLLM, a GPU or a PagedAttention kernel.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

from .kernel_launch_io import canonical_sha256
from .matmul_model_traffic import ratio_mapping
from .paged_kv_blocks import PagedKVError, PoolConfig
from .paged_kv_config import PagedKVConfig
from .paged_kv_examples import EXAMPLES, Example, run_example, words_of
from .paged_kv_scheduler import MODES, FcfsScheduler
from .paged_kv_waste import derivation, figure_3, waste_table
from .paged_kv_workload import (
    SYNTHETIC_RULE,
    LengthSet,
    RequestShape,
    length_sets,
    scheduler_requests,
)

SCHEMA_VERSION = 1
REPORT_KIND = "paged_kv_model"
DIGEST_FIELD = "report_sha256"
SIMULATION_RUNS = (("sharegpt-synthetic", 96), ("alpaca-synthetic", 512))
BLOCK_RULE = (
    "Blocks hold block_size token slots. A sequence maps logical block i to one "
    "physical block. The free list is FIFO: allocation takes the front block "
    "and a freed block joins the back. A block is free exactly when its "
    "reference count is 0."
)
SHARING_RULE = (
    "admit maps one copy of the prompt into every sample of a group; fork maps "
    "every block of a sequence into a new sequence of its group. An append to a "
    "full last block takes a new block. An append to a shared, partly filled "
    "last block copies it first: the writer gets the copy, and the count of the "
    "original drops by 1."
)
PREEMPTION_RULE = (
    "A preemption moves all blocks of a group or none. swap copies each "
    "distinct block of the group to a CPU block with the same count. recompute "
    "frees the blocks of a group of one sequence, keeps its token ids and "
    "stores them again as one prompt step; a group of several sequences swaps."
)
SCHEDULER_RULE = (
    "Each step: running groups decode earliest first, and while the free list "
    "holds fewer blocks than a group needs, the latest running group is "
    "preempted; if no group was preempted, swapped groups return earliest "
    "first; if no group was preempted and none is swapped, arrived groups enter "
    "earliest first until one does not fit. A group fits when the free list "
    "holds its blocks plus one block for each of its sequences."
)
WASTE_RULE = (
    "At decode point g a request holds n = p + g tokens and ends at f = p + o. "
    "A chunk of M slots has used n, reserved f - n and internal M - f. Paging "
    "holds ceil(n / B) blocks; of the empty slots of the last block, reserved "
    "is min(empty, f - n) and internal is the rest. External is the budget "
    "tail that cannot hold one more chunk or block."
)
CAPACITY_RULE = (
    "The batch is the longest FCFS prefix of a length set whose requests all "
    "fit at their final length. Its waste sums the averages of its requests "
    "over their o + 1 decode points, and free is the rest of the budget."
)
_STATEMENT = (
    "A pure-Python block manager and an FCFS scheduler ran on the CPU of this "
    "host on token ids, and a waste model counted slots from declared inputs. "
    "No vLLM, PagedAttention kernel, CUDA, NVIDIA GPU or attention computation "
    "took part, and nothing was timed. Paper numbers are declared inputs, and "
    "the references quote measurements of the paper's authors."
)
EVIDENCE_BOUNDARY: Mapping[str, object] = {
    "simulated_on_cpu": True,
    "model_only": True,
    "vllm_run": False,
    "paged_attention_kernel_run": False,
    "cuda_used": False,
    "nvidia_gpu_used": False,
    "attention_computed": False,
    "timed": False,
    "paper_numbers_declared": True,
    "statement": _STATEMENT,
}


def rule_mapping() -> dict[str, str]:
    """Return the stated rules that every section of a report follows."""

    return {
        "blocks": BLOCK_RULE,
        "sharing": SHARING_RULE,
        "preemption": PREEMPTION_RULE,
        "scheduler": SCHEDULER_RULE,
        "waste": WASTE_RULE,
        "capacity": CAPACITY_RULE,
        "synthetic": SYNTHETIC_RULE,
    }


def example_mapping(item: Example) -> dict[str, object]:
    """Replay one example and record each step and the final tables."""

    manager, steps = run_example(item)
    vocabulary = item.vocabulary()
    names = [name for group in manager.groups() for name in manager.sequences(group)]
    used, unshared = manager.sharing()
    return {
        "name": item.name,
        "figure": item.figure,
        "pool": item.pool.to_mapping(),
        "vocabulary": list(vocabulary),
        "steps": steps,
        "final": {
            "refcounts": [
                {"block": block, "refcount": manager.refcount(block)}
                for block in range(item.pool.gpu_blocks)
                if manager.refcount(block)
            ],
            "words": {name: words_of(manager, name, vocabulary) for name in names},
            "sharing": {"used_blocks": used, "unshared_blocks": unshared},
        },
    }


def run_shapes(lengths: LengthSet, count: int) -> tuple[RequestShape, ...]:
    """Return the first ``count`` requests of a length set; refuse a shorter set.

    A run records ``count`` as its number of requests. A slice of a shorter
    set would hold fewer, and the report would name requests that never ran.
    """

    if len(lengths.shapes) < count:
        raise PagedKVError(
            f"{lengths.key} holds {len(lengths.shapes)} requests and a report run "
            f"needs {count}"
        )
    return lengths.shapes[:count]


def simulation_mapping(config: PagedKVConfig) -> dict[str, object]:
    """Run the FCFS scheduler on the declared pool, in both preemption modes."""

    sets = {item.key: item for item in length_sets(config)}
    block_size = config.default_block_size.value
    gpu_blocks = config.kv_budget_bytes // (block_size * config.kv_bytes_per_token)
    pool = PoolConfig(block_size, gpu_blocks, cpu_blocks=gpu_blocks)
    runs = []
    for key, count in SIMULATION_RUNS:
        shapes = run_shapes(sets[key], count)
        prefix = LengthSet(f"{key}-first", sets[key].workload, sets[key].kind, shapes)
        requests = scheduler_requests(shapes)
        for mode in MODES:
            scheduler = FcfsScheduler(pool, requests, mode)
            while not scheduler.done:
                scheduler.step()
            scheduler.manager.check()
            summary = scheduler.summary()
            if summary.verified_sequences != summary.sequences:
                raise PagedKVError(f"the {key} {mode} run lost a sequence")
            runs.append(
                {
                    "set": key,
                    "requests": count,
                    "mode": mode,
                    "lengths_sha256": prefix.lengths_sha256(),
                    "summary": summary.to_mapping(),
                    "slot_utilization": ratio_mapping(
                        Fraction(
                            summary.filled_slot_steps, summary.allocated_slot_steps
                        )
                    ),
                }
            )
    return {
        "block_size": block_size,
        "gpu_blocks": gpu_blocks,
        "cpu_blocks": gpu_blocks,
        "arrival_step": 0,
        "runs": runs,
    }


def summarize(
    examples: list[Mapping[str, object]],
    simulation: Mapping[str, object],
    waste: list[Mapping[str, object]],
    steps: Mapping[str, object],
) -> dict[str, object]:
    """Count the checks that passed and pick the batch of each set and scheme."""

    runs = simulation["runs"]
    batches: dict[str, dict[str, int]] = {}
    for row in waste:
        batches.setdefault(row["set"], {})[row["scheme"]] = row["batch"]
    return {
        "examples": len(examples),
        "example_steps": sum(len(item["steps"]) for item in examples),
        "kv_bytes_per_token": steps["kv_bytes_per_token"]["bytes"],
        "kv_slots": steps["budget"]["slots"],
        "batches": batches,
        "simulated_runs": len(runs),
        "simulated_requests": sum(run["requests"] for run in runs),
        "verified_sequences": sum(run["summary"]["verified_sequences"] for run in runs),
        "preemptions": sum(
            run["summary"]["swap_outs"] + run["summary"]["recomputes"] for run in runs
        ),
        "peak_cpu_blocks": max(run["summary"]["peak_cpu_blocks"] for run in runs),
    }


def build_report(config: PagedKVConfig) -> dict[str, object]:
    """Replay, simulate and tabulate everything that one config fixes."""

    if type(config) is not PagedKVConfig:
        raise TypeError("config must be PagedKVConfig")
    examples = [example_mapping(item) for item in EXAMPLES]
    simulation = simulation_mapping(config)
    steps = derivation(config)
    waste = waste_table(config)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "config": config.to_mapping(),
        "config_sha256": canonical_sha256(config.to_mapping()),
        "rules": rule_mapping(),
        "examples": examples,
        "simulation": simulation,
        "derivation": steps,
        "length_sets": [item.to_mapping() for item in length_sets(config)],
        "waste": waste,
        "figure_3": figure_3(),
        "summary": summarize(examples, simulation, waste, steps),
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
        raise PagedKVError("report is already sealed")
    return {**report, DIGEST_FIELD: report_digest(report)}
