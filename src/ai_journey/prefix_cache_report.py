"""Sealed report of the Day 87 lab: prefix cache runs and the disaggregation model.

``build_report`` replays the vLLM design page example on the lifecycle, runs
every workload on every block size and cache size of the grid, checks that
every run reads the same KV stand-ins as a run with no cache, and adds the
disaggregation model table with the inputs that feed it: the Day 61 lab plan
of the model and the declared GPU and link inputs. The report embeds the
three referenced configs, so a verifier can rebuild it from the report alone.

Everything in a report follows from the config and those references, so two
builds give the same bytes. The report holds no host name, clock or time:
nothing here was timed. ``seal_report`` adds a SHA-256 over the canonical
JSON of the other fields. The seal detects drift. It is not a signature, and
it proves nothing about vLLM, a GPU, NVLink or InfiniBand.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .kernel_launch_io import canonical_sha256
from .matmul_model_traffic import ratio_mapping
from .prefix_cache_blocks import PrefixCacheError, require
from .prefix_cache_config import PrefixCacheConfig, load_config
from .prefix_cache_disagg import (
    LINKS,
    VERDICTS,
    build_inputs,
    inputs_mapping,
    model_cells,
    read_references,
)
from .prefix_cache_lifecycle import (
    DESIGN_BLOCK_SIZE,
    DESIGN_BLOCKS,
    Admission,
    Release,
    replay_design_example,
)
from .prefix_cache_workload import cold_kv_sha256, run_grid

SCHEMA_VERSION = 1
REPORT_KIND = "prefix_cache_disaggregation_model"
DIGEST_FIELD = "report_sha256"
KEY_RULE = (
    "A full block's key is SHA-256 of the canonical JSON [parent key, token ids], "
    "with a null parent for the first block. Only full blocks get a key."
)
HIT_RULE = (
    "A prompt hits the longest run of leading full-block keys in the map, capped "
    "at prompt tokens - 1 rounded down to whole blocks. A lookup takes the first "
    "block that holds a key. The hit tokens are the prefill tokens saved."
)
ALLOCATE_RULE = (
    "Admission touches the hits, which takes free ones out of the free queue, "
    "then pops the other blocks from the head of the queue and evicts any key "
    "that they hold. Prefill or decode keys a block as soon as it is full."
)
RELEASE_RULE = (
    "A finished request releases its blocks in reverse order. A block at count "
    "zero joins the tail of the free queue. A full block keeps its key there: a "
    "cached free block. A partial block has no key."
)
EVICT_RULE = (
    "Eviction drops keys only from blocks in the free queue, oldest first, so it "
    "never reaches a block in use."
)
STAND_IN_RULE = (
    "Each slot holds SHA-256(previous stand-in + 4-byte big-endian token id) cut "
    "to 16 bytes, a stand-in for K and V that changes when any earlier token "
    "changes. A run's digest is SHA-256 over each request's SHA-256 of its "
    "stand-ins, in request order."
)
STREAM_RULE = (
    "Token ids and lengths are 32-bit big-endian words of SHA-256 of "
    "'ai-journey-prefix-cache:<label>:<seed>:<counter>', modulo the vocabulary "
    "or the length span."
)
RUN_RULE = (
    "Each step admits the oldest waiting requests that may start, up to "
    "max_running, while the free blocks cover the whole life of each one after "
    "the blocks that running requests still need. Then every running request "
    "decodes one token."
)
MODEL_RULE = (
    "t_p = max(F_p / C, W / B); t_d = max(F_d / C, M_d / B) at context "
    "P + O // 2; t_c = max((F_d + (D / O) F_p) / C, M_d / B); I = O (t_c - t_d); "
    "t_kv = latency + P b / R. Moving the KV costs less when t_kv < I, and the "
    "link keeps up when (D / O) t_kv <= t_d."
)
_STATEMENT = (
    "A Python simulator ran the prefix cache on the CPU of this host with "
    "synthetic token ids and KV stand-ins. No tokenizer, model weights, vLLM "
    "server, GPU, NVLink or InfiniBand link took part, and nothing was timed. "
    "Every time in the disaggregation table comes from the Day 61 lab plan of the "
    "model, declared GPU and link inputs and the stated formulas: it is a model, "
    "not a measurement."
)
EVIDENCE_BOUNDARY: Mapping[str, object] = {
    "simulated_on_cpu": True,
    "vllm_used": False,
    "tokenizer_used": False,
    "model_weights_used": False,
    "gpu_used": False,
    "cuda_used": False,
    "nvlink_used": False,
    "infiniband_used": False,
    "timed": False,
    "disaggregation_is_model": True,
    "statement": _STATEMENT,
}


class PrefixCacheCheckError(PrefixCacheError):
    """Raised when a simulated run of a build reads KV that a cold run would not."""


def rule_mapping() -> dict[str, str]:
    """Return the stated rules that every section of a report follows."""

    return {
        "key": KEY_RULE,
        "hit": HIT_RULE,
        "allocate": ALLOCATE_RULE,
        "release": RELEASE_RULE,
        "evict": EVICT_RULE,
        "stand_in": STAND_IN_RULE,
        "stream": STREAM_RULE,
        "run": RUN_RULE,
        "model": MODEL_RULE,
    }


def _step_mapping(entry) -> dict[str, object]:
    step, result = entry.step, entry.result
    item: dict[str, object] = {
        "time": step.time,
        "operation": step.operation,
        "request": step.request_id,
        "from_page": step.from_page,
        "prompt_tokens": 0,
        "decode_tokens": 0,
        "hit_blocks": [],
        "hit_tokens": 0,
        "new_blocks": [],
        "evicted": [],
        "cached": [],
        "released": [],
        "freed": [],
    }
    if type(result) is Admission:
        item.update(
            prompt_tokens=result.prompt_tokens,
            hit_blocks=list(result.hit_blocks),
            hit_tokens=result.hit_tokens,
            new_blocks=list(result.new_blocks),
            evicted=list(result.evicted),
            cached=list(result.cached),
        )
    elif type(result) is Release:
        item.update(released=list(result.order), freed=list(result.freed))
    elif step.operation == "decode":
        item.update(
            decode_tokens=len(result),
            new_blocks=[one.block for one in result if one.allocated],
            evicted=[block for one in result for block in one.evicted],
            cached=[one.block for one in result if one.cached],
        )
    else:
        item.update(evicted=list(result))
    item.update(
        block_table=list(entry.table(step.request_id)),
        free_queue=list(entry.free_queue),
        cached_free=list(entry.cached_free),
    )
    return item


def example_mapping() -> dict[str, object]:
    """Replay the design page example and record every step with its free queue."""

    manager, trace = replay_design_example()
    stats = manager.stats()
    return {
        "block_size": DESIGN_BLOCK_SIZE,
        "blocks": DESIGN_BLOCKS,
        "steps": [_step_mapping(entry) for entry in trace],
        "prompt_tokens": stats.query_tokens,
        "hit_tokens": stats.hit_tokens,
        "computed_prefill_tokens": stats.computed_prefill_tokens,
        "hit_rate": ratio_mapping(stats.hit_rate),
        "evictions": stats.evictions,
        "peak_used_blocks": stats.peak_used_blocks,
    }


def cache_mapping(config: PrefixCacheConfig) -> dict[str, object]:
    """Run the grid, check every run against a cold run, and list the results."""

    grid = config.grid
    workloads = []
    cold: dict[str, str] = {}
    for workload in grid.workloads:
        requests = workload.build(grid.seed, grid.vocab_size)
        cold[workload.name] = cold_kv_sha256(requests)
        workloads.append(
            {
                "name": workload.name,
                "requests": len(requests),
                "prompt_tokens": sum(len(spec.prompt) for spec in requests),
                "output_tokens": sum(len(spec.output) for spec in requests),
                "longest_request_tokens": max(spec.total_tokens for spec in requests),
                "cold_kv_sha256": cold[workload.name],
            }
        )
    runs = []
    for result in run_grid(grid):
        matches = result.kv_sha256 == cold[result.workload]
        if not matches:
            raise PrefixCacheCheckError(
                f"{result.workload} at block size {result.block_size} and "
                f"{result.cache_tokens} tokens read KV that a cold run would not"
            )
        runs.append({**result.to_mapping(), "kv_matches_cold_run": matches})
    return {"workloads": workloads, "runs": runs}


def disaggregation_mapping(
    config: PrefixCacheConfig, references: Mapping
) -> dict[str, object]:
    """Return the model inputs and every cell of the model grid."""

    inputs = build_inputs(config.disaggregation, references)
    return {
        "model": True,
        "measured": False,
        "math_path": config.disaggregation.math_path,
        "decode_streams": config.disaggregation.decode_streams,
        "inputs": inputs_mapping(inputs),
        "cells": [cell.to_mapping() for cell in model_cells(inputs)],
    }


def summarize(
    example: Mapping[str, object],
    cache: Mapping[str, object],
    disaggregation: Mapping[str, object],
) -> dict[str, object]:
    """Count the checks that passed and the verdicts of each link."""

    runs = cache["runs"]
    cells = disaggregation["cells"]
    best = {}
    for workload in cache["workloads"]:
        mine = [run for run in runs if run["workload"] == workload["name"]]
        top = max(
            mine,
            key=lambda run: (
                run["hit_tokens"],
                -run["block_size"],
                -run["cache_tokens"],
            ),
        )
        best[workload["name"]] = {
            "block_size": top["block_size"],
            "cache_tokens": top["cache_tokens"],
            "hit_rate": top["hit_rate"],
        }
    return {
        "example_steps": len(example["steps"]),
        "example_steps_from_page": sum(step["from_page"] for step in example["steps"]),
        "runs": len(runs),
        "runs_matching_cold_kv": sum(run["kv_matches_cold_run"] for run in runs),
        "saved_prefill_tokens": sum(run["hit_tokens"] for run in runs),
        "best_hit_rate": best,
        "cells": len(cells),
        "prefill_compute_bound_cells": sum(
            cell["prefill_bound"] == "compute" for cell in cells
        ),
        "decode_memory_bound_cells": sum(
            cell["decode_bound"] == "memory" for cell in cells
        ),
        "verdicts": {
            link: {
                verdict: sum(
                    entry["verdict"] == verdict
                    for cell in cells
                    for entry in cell["links"]
                    if entry["link"] == link
                )
                for verdict in VERDICTS
            }
            for link in LINKS
        },
    }


def build_report(config: PrefixCacheConfig, references: Mapping) -> dict[str, object]:
    """Simulate, model and tabulate everything that one config and its references fix."""

    if type(config) is not PrefixCacheConfig:
        raise TypeError("config must be PrefixCacheConfig")
    require(isinstance(references, Mapping), "references must be a mapping")
    disaggregation = disaggregation_mapping(config, references)
    example = example_mapping()
    cache = cache_mapping(config)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "config": config.to_mapping(),
        "config_sha256": canonical_sha256(config.to_mapping()),
        "references": {role: dict(item) for role, item in references.items()},
        "rules": rule_mapping(),
        "lifecycle_example": example,
        "cache": cache,
        "disaggregation": disaggregation,
        "summary": summarize(example, cache, disaggregation),
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
    }


def build_from_file(path: Path) -> tuple[PrefixCacheConfig, dict[str, object]]:
    """Load a config file and its references beside it; return the unsealed report."""

    config = load_config(path)
    references = read_references(config.disaggregation, path.parent)
    return config, build_report(config, references)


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
        raise PrefixCacheError("report is already sealed")
    return {**report, DIGEST_FIELD: report_digest(report)}
