"""The radix cache against the Day 87 block cache, on the same work and budget.

Each grid run takes its workloads, block sizes, cache sizes and batch limit
from the pinned Day 87 config, so both designs serve the same requests with
the same token budget. A cache size counts KV slots in tokens. Thus a block
cache of 4096 tokens at block size 16 has 256 blocks, and a radix cache of
4096 tokens has 4096 pages of one token. Every grid run keeps the Day 87
run rule in arrival order. The sides are each Day 87 block size, the radix
cache with the paper's insert rule ``finish`` and the lab rule ``prefill``.

Five small cases isolate the points where the two designs differ:

1. ``prefix-ends-inside-a-block``: a shared prefix that ends inside a block
   hits only the whole blocks before it in the block cache;
2. ``fully-cached-prompt``: both caps leave the last prompt token to
   compute, but the block cache rounds the cap down to whole blocks;
3. ``partial-last-block``: a released partial block has no key, so the
   block cache drops its tokens and the radix cache keeps them;
4. ``same-step-sharing``: the block cache keys a full block right after
   prefill, so a request in the same step hits it. With the paper's rule, a
   request enters the tree only when it finishes;
5. ``whole-leaf-eviction``: the radix cache evicts a whole leaf for one
   token, and the block cache evicts one block.
"""

from __future__ import annotations

from dataclasses import dataclass

from .prefix_cache_workload import CacheGrid, RequestSpec, cold_kv_sha256
from .radix_cache_runs import RunRecord, make_side, run_requests
from .radix_cache_tree import (
    INSERT_RULES,
    RadixCacheCheckError,
    require,
    require_count,
)

CASE_BLOCK_SIZE = 4


def grid_sides(block_sizes: tuple[int, ...]) -> tuple[str, ...]:
    """Return the side labels of the grid: each block size, then each radix rule."""

    return tuple(f"block-{size}" for size in block_sizes) + tuple(
        f"radix-{rule}" for rule in INSERT_RULES
    )


def workload_mapping(grid: CacheGrid) -> list[dict[str, object]]:
    """Describe each Day 87 workload and the KV digest of a run with no cache."""

    found = []
    for workload in grid.workloads:
        requests = workload.build(grid.seed, grid.vocab_size)
        found.append(
            {
                "name": workload.name,
                "requests": len(requests),
                "prompt_tokens": sum(len(spec.prompt) for spec in requests),
                "output_tokens": sum(len(spec.output) for spec in requests),
                "longest_request_tokens": max(spec.total_tokens for spec in requests),
                "cold_kv_sha256": cold_kv_sha256(requests),
            }
        )
    return found


def compare_runs(grid: CacheGrid) -> tuple[RunRecord, ...]:
    """Run every workload on every side and cache size, in arrival order."""

    require(type(grid) is CacheGrid, "grid must be the Day 87 CacheGrid")
    runs = []
    for workload in grid.workloads:
        requests = workload.build(grid.seed, grid.vocab_size)
        cold = cold_kv_sha256(requests)
        for cache_tokens in grid.cache_tokens:
            for cache in grid_sides(grid.block_sizes):
                record = run_requests(
                    requests,
                    make_side(cache, cache_tokens),
                    workload=workload.name,
                    order="fcfs",
                    max_running=grid.max_running,
                )
                if record.kv_sha256 != cold:
                    raise RadixCacheCheckError(
                        f"{workload.name} on {cache} at {cache_tokens} tokens read "
                        "KV that a run with no cache would not"
                    )
                runs.append(record)
    return tuple(runs)


@dataclass(frozen=True)
class DifferenceCase:
    """A tiny run that shows one point where the two designs differ."""

    name: str
    cache_tokens: int
    max_running: int
    requests: tuple[RequestSpec, ...]

    def __post_init__(self) -> None:
        require(type(self.name) is str and bool(self.name), "a case needs a name")
        require_count(self.cache_tokens, "cache_tokens", CASE_BLOCK_SIZE, 1 << 12)
        require(self.cache_tokens % CASE_BLOCK_SIZE == 0, "cases use whole blocks")
        require_count(self.max_running, "max_running", 1, 8)
        require(
            type(self.requests) is tuple
            and self.requests
            and all(type(item) is RequestSpec for item in self.requests),
            "a case holds a nonempty tuple of RequestSpec",
        )


def _spec(name: str, prompt, output, after: str | None = None) -> RequestSpec:
    return RequestSpec(name, tuple(prompt), tuple(output), after)


_TWENTY = tuple(range(1, 21))
CASES = (
    DifferenceCase(
        "prefix-ends-inside-a-block",
        64,
        1,
        (
            _spec("r1", range(1, 11), (90,)),
            _spec("r2", (1, 2, 3, 4, 5, 6, 21, 22, 23, 24), (91,), "r1"),
        ),
    ),
    DifferenceCase(
        "fully-cached-prompt",
        64,
        1,
        (
            _spec("r1", range(1, 17), (90,)),
            _spec("r2", range(1, 17), (91,), "r1"),
        ),
    ),
    DifferenceCase(
        "partial-last-block",
        64,
        1,
        (
            _spec("r1", range(1, 7), (7, 8, 9)),
            _spec("r2", (*range(1, 10), 30), (91,), "r1"),
        ),
    ),
    DifferenceCase(
        "same-step-sharing",
        64,
        2,
        (
            _spec("r1", (*range(1, 9), 11, 12), (90,)),
            _spec("r2", (*range(1, 9), 21, 22), (91,)),
        ),
    ),
    DifferenceCase(
        "whole-leaf-eviction",
        28,
        1,
        (
            _spec("r1", _TWENTY, (21, 22, 23, 24)),
            _spec("r2", (50, 51, 52, 53, 54), (55,), "r1"),
            _spec("r3", _TWENTY, (90,), "r2"),
        ),
    ),
)
CASE_SIDES = (f"block-{CASE_BLOCK_SIZE}",) + tuple(f"radix-{r}" for r in INSERT_RULES)


def run_case(case: DifferenceCase) -> dict[str, object]:
    """Run one case on each case side; return each request's hit and the counts."""

    require(type(case) is DifferenceCase, "case must be DifferenceCase")
    cold = cold_kv_sha256(case.requests)
    sides = []
    for cache in CASE_SIDES:
        side = make_side(cache, case.cache_tokens)
        record = run_requests(
            case.requests,
            side,
            workload=case.name,
            order="fcfs",
            max_running=case.max_running,
        )
        if record.kv_sha256 != cold:
            raise RadixCacheCheckError(f"case {case.name} on {cache} broke KV")
        sides.append(
            {
                "cache": cache,
                "hit_tokens": [side.hits[spec.request_id] for spec in case.requests],
                "evicted_tokens": record.counts["evicted_tokens"],
                "peak_cached_tokens": record.counts["peak_cached_tokens"],
                "kv_matches_cold_run": True,
            }
        )
    return {
        "name": case.name,
        "block_size": CASE_BLOCK_SIZE,
        "cache_tokens": case.cache_tokens,
        "max_running": case.max_running,
        "requests": [
            {
                "request": spec.request_id,
                "prompt": list(spec.prompt),
                "output": list(spec.output),
                "after": spec.after,
            }
            for spec in case.requests
        ],
        "sides": sides,
    }


def case_mappings() -> list[dict[str, object]]:
    """Run every case, in the order of ``CASES``."""

    return [run_case(case) for case in CASES]
