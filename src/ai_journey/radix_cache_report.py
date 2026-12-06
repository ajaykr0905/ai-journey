"""Sealed report of the Day 89 lab: the radix cache, the comparison and the orders.

``build_report`` replays the worked example on the radix tree, runs the
five difference cases, runs the Day 87 workloads on each side and cache size
in arrival order, runs both orders on each radix rule with the declared
token costs, and runs the Theorem 3.1 batch and the starvation case. Every
run must read the same KV stand-ins as a run with no cache. The report
embeds the Day 87 config that it pins, so a verifier can rebuild it from the
report alone.

Everything in a report follows from the config and that reference, so two
builds give the same bytes. The report holds no host name, clock or time:
nothing here was timed, and each time is the declared cost model.
``seal_report`` adds a SHA-256 over the canonical JSON of the other fields.
The seal detects drift. It is not a signature, and it proves nothing about
SGLang, vLLM or a GPU.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .kernel_launch_io import canonical_sha256
from .matmul_model_traffic import ratio_mapping
from .prefix_cache_report import STAND_IN_RULE, STREAM_RULE
from .radix_cache_compare import (
    CASE_SIDES,
    case_mappings,
    compare_runs,
    grid_sides,
    workload_mapping,
)
from .radix_cache_config import (
    COST_NAMES,
    RadixCacheConfig,
    load_config,
    parse_workloads,
    read_workloads,
)
from .radix_cache_runs import ORDERS
from .radix_cache_schedule import (
    SCHEDULE_SIDES,
    schedule_runs,
    starvation_mapping,
    theorem_mapping,
    throughput_mapping,
)
from .radix_cache_tree import (
    EXAMPLE_CAPACITY,
    EXAMPLE_INSERT_RULE,
    RadixAdmission,
    RadixCacheCheckError,
    RadixCacheError,
    RadixRelease,
    edge_text,
    replay_example,
    require,
)

SCHEMA_VERSION = 1
REPORT_KIND = "radix_cache_scheduling_model"
DIGEST_FIELD = "report_sha256"
RULES = {
    "tree": (
        "A radix tree maps runs of token ids to KV stand-ins, one page for each "
        "token. A match or an insert that ends inside an edge splits the node. "
        "The upper part takes the head of the edge, the count and the stamp."
    ),
    "match": (
        "A hit is the longest cached prefix of the prompt without its last "
        "token. Each match and each insert takes the next clock tick and stamps "
        "every node on its path. A peek changes nothing."
    ),
    "lock": (
        "Admission locks the matched path before it takes tokens. A node counts "
        "the running requests whose locked path holds it. Finish inserts the "
        "request and then drops its lock."
    ),
    "insert": (
        "With the rule finish, a request enters the tree when it finishes, as in "
        "Algorithm 1. With the rule prefill, its prompt enters right after its "
        "prefill. Held tokens that the tree already has are freed as duplicates."
    ),
    "evict": (
        "When a reservation finds too few free tokens, the cache evicts whole "
        "leaves at count zero, least recently stamped first, until enough tokens "
        "are free. A parent that loses its last child joins the candidates."
    ),
    "pool": (
        "Tree tokens and the private tokens of running requests share one pool "
        "of cache_tokens tokens."
    ),
    "block": (
        "A block side is the Day 87 block cache with its own rules, at a block "
        "size of the embedded Day 87 config."
    ),
    "run": (
        "Each step admits ready requests in the order of the run, up to "
        "max_running, while each one fits its whole life after what running "
        "requests still need, and stops at the first that does not fit. Then "
        "each running request decodes one token."
    ),
    "order": (
        "fcfs keeps arrival order. lspf sorts the ready requests once in each "
        "step by the hit that each one would get now, longest first, and keeps "
        "arrival order on a tie."
    ),
    "peaks": (
        "Peak cached tokens: for blocks, the tokens in blocks in use or in cached "
        "free blocks. For the radix cache, the tree tokens and the private tokens. "
        "Peak used slots: used blocks times the block size, or protected and "
        "private tokens."
    ),
    "counts": (
        "evictions counts evicted blocks on a block side and evicted nodes on a "
        "radix side. evicted_tokens counts the evicted tokens on each side. "
        "duplicates counts the duplicate full blocks that a block side keeps, "
        "and the duplicate tokens that the radix tree frees. A block side has no "
        "splits."
    ),
    "wait": (
        "A request may start at step 0, or in the step after the request that it "
        "waits for finishes. Its wait is the steps from then to its admission."
    ),
    "time": (
        "Simulated seconds are (c_p x computed prefill tokens + c_d x decode "
        "tokens) / 10**6, with the declared costs c_p and c_d in microseconds. "
        "Throughput is decode tokens over simulated seconds."
    ),
    "stand_in": STAND_IN_RULE,
    "stream": STREAM_RULE,
}
_STATEMENT = (
    "A Python simulator ran a radix tree prefix cache and the Day 87 block cache "
    "on the CPU of this host, with synthetic token ids and KV stand-ins. No "
    "tokenizer, model weights, SGLang or vLLM server, GPU or CUDA took part, and "
    "nothing was timed. Each time in the report comes from two declared costs "
    "for each token: it is a model, not a measurement."
)
EVIDENCE_BOUNDARY: Mapping[str, object] = {
    "simulated_on_cpu": True,
    "sglang_used": False,
    "vllm_used": False,
    "tokenizer_used": False,
    "model_weights_used": False,
    "gpu_used": False,
    "cuda_used": False,
    "timed": False,
    "times_are_declared_cost_model": True,
    "statement": _STATEMENT,
}


def rule_mapping() -> dict[str, str]:
    """Return the stated rules that every section of a report follows."""

    return dict(RULES)


def _edges(edges) -> list[str]:
    return [edge_text(edge) for edge in edges]


def _step_mapping(entry) -> dict[str, object]:
    step, result = entry.step, entry.result
    item: dict[str, object] = {
        "time": step.time,
        "operation": step.operation,
        "request": step.request_id,
        "prompt_tokens": 0,
        "decode_tokens": 0,
        "hit_tokens": 0,
        "computed_tokens": 0,
        "splits": [],
        "evicted": [],
        "inserted_tokens": 0,
        "duplicate_tokens": 0,
    }
    if type(result) is RadixAdmission:
        item.update(
            prompt_tokens=result.prompt_tokens,
            hit_tokens=result.hit_tokens,
            computed_tokens=result.computed_tokens,
            splits=[[edge_text(s.upper), edge_text(s.lower)] for s in result.splits],
            evicted=_edges(result.evicted),
            inserted_tokens=result.inserted_tokens,
            duplicate_tokens=result.duplicate_tokens,
        )
    elif type(result) is RadixRelease:
        item.update(
            splits=[[edge_text(s.upper), edge_text(s.lower)] for s in result.splits],
            inserted_tokens=result.inserted_tokens,
            duplicate_tokens=result.duplicate_tokens,
        )
    elif step.operation == "decode":
        item.update(
            decode_tokens=len(result),
            evicted=[edge for one in result for edge in _edges(one.evicted)],
        )
    else:
        item.update(evicted=_edges(result))
    item.update(
        tree=entry.tree,
        free_tokens=entry.free_tokens,
        evictable_tokens=entry.evictable_tokens,
        protected_tokens=entry.protected_tokens,
        private_tokens=entry.private_tokens,
    )
    return item


def example_mapping() -> dict[str, object]:
    """Replay the worked example and record each step with the tree after it."""

    manager, trace = replay_example()
    stats = manager.stats()
    return {
        "cache_tokens": EXAMPLE_CAPACITY,
        "insert_rule": EXAMPLE_INSERT_RULE,
        "steps": [_step_mapping(entry) for entry in trace],
        "prompt_tokens": stats.query_tokens,
        "hit_tokens": stats.hit_tokens,
        "computed_prefill_tokens": stats.computed_prefill_tokens,
        "hit_rate": ratio_mapping(stats.hit_rate),
        "splits": stats.splits,
        "evicted_nodes": stats.evicted_nodes,
        "evicted_tokens": stats.evicted_tokens,
        "duplicate_tokens": stats.duplicate_tokens,
        "peak_used_tokens": stats.peak_used_tokens,
        "peak_cached_tokens": stats.peak_cached_tokens,
    }


def compare_mapping(grid) -> dict[str, object]:
    """Describe the Day 87 workloads and list every run of the comparison grid."""

    workloads = workload_mapping(grid)
    cold = {item["name"]: item["cold_kv_sha256"] for item in workloads}
    runs = []
    for record in compare_runs(grid):
        if record.kv_sha256 != cold[record.workload]:
            raise RadixCacheCheckError(f"{record.workload} on {record.cache} broke KV")
        runs.append({**record.to_mapping(), "kv_matches_cold_run": True})
    return {
        "sides": list(grid_sides(grid.block_sizes)),
        "workloads": workloads,
        "runs": runs,
    }


def schedule_mapping(config: RadixCacheConfig, grid) -> dict[str, object]:
    """List both orders on each radix rule, the theorem batch and the starvation case."""

    costs = config.token_costs
    cold = {item["name"]: item["cold_kv_sha256"] for item in workload_mapping(grid)}
    runs = []
    for record in schedule_runs(grid):
        if record.kv_sha256 != cold[record.workload]:
            raise RadixCacheCheckError(f"{record.workload} on {record.cache} broke KV")
        runs.append({**throughput_mapping(record, costs), "kv_matches_cold_run": True})
    return {
        "sides": list(SCHEDULE_SIDES),
        "orders": list(ORDERS),
        "costs_microseconds": {
            name: ratio_mapping(item.fraction)
            for name, item in zip(COST_NAMES, config.costs)
        },
        "runs": runs,
        "theorem": theorem_mapping(),
        "starvation": starvation_mapping(),
    }


def _ratio_key(ratio: Mapping) -> tuple[int, int]:
    return ratio["numerator"], ratio["denominator"]


def _greater(left: Mapping, right: Mapping) -> bool:
    a, b = _ratio_key(left)
    c, d = _ratio_key(right)
    return a * d > c * b


def summarize(
    example: Mapping, cases: list, compare: Mapping, schedule: Mapping
) -> dict[str, object]:
    """Count the checks that passed and the main comparisons of the sections."""

    runs = compare["runs"]
    saved = {
        side: sum(run["hit_tokens"] for run in runs if run["cache"] == side)
        for side in compare["sides"]
    }
    by_cell: dict[tuple, dict[str, Mapping]] = {}
    for run in schedule["runs"]:
        by_cell.setdefault((run["workload"], run["cache"], run["cache_tokens"]), {})[
            run["order"]
        ] = run
    changes = {}
    for side in schedule["sides"]:
        cells = [pair for (_, cache, _), pair in by_cell.items() if cache == side]
        changes[side] = {
            "more_hits": sum(
                p["lspf"]["hit_tokens"] > p["fcfs"]["hit_tokens"] for p in cells
            ),
            "same_hits": sum(
                p["lspf"]["hit_tokens"] == p["fcfs"]["hit_tokens"] for p in cells
            ),
            "fewer_hits": sum(
                p["lspf"]["hit_tokens"] < p["fcfs"]["hit_tokens"] for p in cells
            ),
            "longer_max_wait": sum(
                p["lspf"]["max_wait_steps"] > p["fcfs"]["max_wait_steps"] for p in cells
            ),
            "higher_throughput": sum(
                _greater(
                    p["lspf"]["output_tokens_per_simulated_second"],
                    p["fcfs"]["output_tokens_per_simulated_second"],
                )
                for p in cells
            ),
        }
    theorem = {
        row["order"]: row["reaches_bound"] for row in schedule["theorem"]["orders"]
    }
    starvation = schedule["starvation"]
    return {
        "example_steps": len(example["steps"]),
        "example_hit_rate": example["hit_rate"],
        "cases": len(cases),
        "case_hit_tokens": {
            case["name"]: {
                side["cache"]: sum(side["hit_tokens"]) for side in case["sides"]
            }
            for case in cases
        },
        "compare_runs": len(runs),
        "compare_runs_matching_cold_kv": sum(
            run["kv_matches_cold_run"] for run in runs
        ),
        "saved_prefill_tokens": saved,
        "schedule_runs": len(schedule["runs"]),
        "schedule_runs_matching_cold_kv": sum(
            run["kv_matches_cold_run"] for run in schedule["runs"]
        ),
        "lspf_against_fcfs": changes,
        "theorem_reaches_bound": theorem,
        "cold_wait_steps": {
            order: [
                row["cold_wait_steps"] for row in starvation if row["order"] == order
            ]
            for order in ORDERS
        },
    }


def build_report(
    config: RadixCacheConfig, reference: Mapping[str, object]
) -> dict[str, object]:
    """Simulate and tabulate everything that one config and its reference fix."""

    if type(config) is not RadixCacheConfig:
        raise TypeError("config must be RadixCacheConfig")
    require(
        isinstance(reference, Mapping)
        and set(reference) == {"file", "sha256", "content"}
        and reference["file"] == config.workloads.file
        and reference["sha256"] == config.workloads.sha256,
        "reference must be the pinned Day 87 file, digest and content",
    )
    grid = parse_workloads(reference["content"], config.workloads).grid
    example = example_mapping()
    cases = case_mappings()
    compare = compare_mapping(grid)
    schedule = schedule_mapping(config, grid)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "config": config.to_mapping(),
        "config_sha256": canonical_sha256(config.to_mapping()),
        "references": {"workloads": dict(reference)},
        "rules": rule_mapping(),
        "tree_example": example,
        "cases": cases,
        "case_sides": list(CASE_SIDES),
        "compare": compare,
        "schedule": schedule,
        "summary": summarize(example, cases, compare, schedule),
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
    }


def build_from_file(path: Path) -> tuple[RadixCacheConfig, dict[str, object]]:
    """Load a config file and the Day 87 file beside it; return the unsealed report."""

    config = load_config(path)
    reference, _ = read_workloads(config, path.parent)
    return config, build_report(config, reference)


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
        raise RadixCacheError("report is already sealed")
    return {**report, DIGEST_FIELD: report_digest(report)}
