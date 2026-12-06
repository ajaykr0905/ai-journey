"""Cache-aware scheduling: longest-shared-prefix-first against first-come-first-served.

The paragraph "Cache-aware scheduling" in Section 3 of the SGLang paper sorts
the waiting requests by matched prefix length and serves the longer matches
first, "instead of using a first-come, first-served schedule". Algorithm 1
in Appendix A.2 does this for continuous batching. Theorem 3.1 states that a
depth-first order of the requests' radix tree reaches the optimal hit rate
of an offline batch when the cache holds at least the longest request, and
that the longest-shared-prefix-first order is such an order. The same
paragraph states: "While greedy cache-aware scheduling can achieve high
throughput, it can lead to starvation."

This module runs three things on the radix cache, in both orders:

1. the Day 87 workloads at the Day 87 cache sizes, with each insert rule.
   The simulated time of a run is ``c_p P + c_d D`` for P computed prefill
   tokens and D decode tokens, where ``c_p`` and ``c_d`` are declared costs
   for each token. The model has no step cost, so a larger batch gains
   nothing, and an order changes the time only through the prefill tokens
   that it saves;
2. the Theorem 3.1 batch: 18 prompts on a tree of three levels, a cache of
   one request and one request at a time. The longest-shared-prefix-first
   order must compute each edge of the prompt tree exactly once;
3. the starvation case: one cold request among n hot requests that share a
   prefix, one request at a time. In arrival order the cold request waits
   for one hot request. In the cache-aware order it waits for all n of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256

from .matmul_model_traffic import ratio_mapping
from .prefix_cache_workload import CacheGrid, RequestSpec
from .radix_cache_runs import ORDERS, RadixSide, RunRecord, run_requests
from .radix_cache_tree import INSERT_RULES, require

MAX_COST_MICROSECONDS = Fraction(10**6)
SCHEDULE_SIDES = tuple(f"radix-{rule}" for rule in INSERT_RULES)


@dataclass(frozen=True)
class TokenCosts:
    """The declared cost of one prefill token and one decode token, in microseconds."""

    prefill_microseconds: Fraction
    decode_microseconds: Fraction

    def __post_init__(self) -> None:
        for name in ("prefill_microseconds", "decode_microseconds"):
            value = getattr(self, name)
            require(
                type(value) is Fraction and 0 < value <= MAX_COST_MICROSECONDS,
                f"{name} must be a Fraction in (0, {MAX_COST_MICROSECONDS}]",
            )

    def seconds(self, prefill_tokens: int, decode_tokens: int) -> Fraction:
        """Return the simulated seconds of the computed prefill and decode tokens."""

        require(
            type(prefill_tokens) is int
            and type(decode_tokens) is int
            and prefill_tokens >= 0
            and decode_tokens >= 1,
            "token counts must be integers, with at least one decode token",
        )
        total = (
            self.prefill_microseconds * prefill_tokens
            + self.decode_microseconds * decode_tokens
        )
        return total / 10**6


def throughput_mapping(record: RunRecord, costs: TokenCosts) -> dict[str, object]:
    """Return a run with its simulated seconds and output tokens per second."""

    counts = record.counts
    seconds = costs.seconds(counts["computed_prefill_tokens"], counts["decode_tokens"])
    return {
        **record.to_mapping(),
        "simulated_seconds": ratio_mapping(seconds),
        "output_tokens_per_simulated_second": ratio_mapping(
            counts["decode_tokens"] / seconds
        ),
    }


def schedule_runs(grid: CacheGrid) -> tuple[RunRecord, ...]:
    """Run every Day 87 workload on each radix rule and cache size, in both orders."""

    require(type(grid) is CacheGrid, "grid must be the Day 87 CacheGrid")
    runs = []
    for workload in grid.workloads:
        requests = workload.build(grid.seed, grid.vocab_size)
        for cache_tokens in grid.cache_tokens:
            for rule in INSERT_RULES:
                for order in ORDERS:
                    runs.append(
                        run_requests(
                            requests,
                            RadixSide(cache_tokens, rule),
                            workload=workload.name,
                            order=order,
                            max_running=grid.max_running,
                        )
                    )
    return tuple(runs)


# The Theorem 3.1 batch: 3 first segments of 16 tokens, 3 second segments of 8
# tokens under each, and 2 leaves of 4 tokens under each of those. Each prompt
# is one path, and each request decodes 2 tokens. The cache holds exactly one
# request, and the arrival order sorts the requests by the SHA-256 of their ids.
THEOREM_FANOUT = (3, 3, 2)
THEOREM_SEGMENTS = (16, 8, 4)
THEOREM_OUTPUT = 2
THEOREM_RULE = "finish"


def theorem_requests() -> tuple[RequestSpec, ...]:
    """Build the Theorem 3.1 batch in its arrival order."""

    first, second, third = THEOREM_FANOUT
    a, b, c = THEOREM_SEGMENTS
    found = []
    for g in range(first):
        for s in range(second):
            for leaf in range(third):
                index = (g * second + s) * third + leaf
                prompt = (
                    tuple(10000 + 100 * g + i for i in range(a))
                    + tuple(20000 + 100 * (g * second + s) + i for i in range(b))
                    + tuple(30000 + 100 * index + i for i in range(c))
                )
                output = tuple(40000 + 10 * index + i for i in range(THEOREM_OUTPUT))
                found.append(RequestSpec(f"tree-{g}{s}{leaf}", prompt, output, None))
    return tuple(
        sorted(found, key=lambda spec: sha256(spec.request_id.encode()).digest())
    )


def tree_edge_tokens(prompts: tuple[tuple[int, ...], ...]) -> int:
    """Return the sum of the edge lengths of the radix tree of ``prompts``.

    Each token of an edge stands for one distinct prompt prefix, so the sum
    is the count of distinct nonempty prefixes: the prefill tokens that any
    order must compute at least once, the lower bound in the proof of
    Theorem 3.1.
    """

    prefixes = set()
    for prompt in prompts:
        prefixes.update(prompt[:end] for end in range(1, len(prompt) + 1))
    return len(prefixes)


def theorem_mapping() -> dict[str, object]:
    """Run the Theorem 3.1 batch in both orders and compare it with the bound."""

    requests = theorem_requests()
    capacity = max(spec.total_tokens for spec in requests)
    bound = tree_edge_tokens(tuple(spec.prompt for spec in requests))
    prompt_tokens = sum(len(spec.prompt) for spec in requests)
    rows = []
    for order in ORDERS:
        record = run_requests(
            requests,
            RadixSide(capacity, THEOREM_RULE),
            workload="theorem-3-1-batch",
            order=order,
            max_running=1,
        )
        computed = record.counts["computed_prefill_tokens"]
        rows.append(
            {
                "order": order,
                "computed_prefill_tokens": computed,
                "hit_tokens": record.counts["hit_tokens"],
                "hit_rate": ratio_mapping(record.hit_rate),
                "reaches_bound": computed == bound,
            }
        )
    return {
        "fanout": list(THEOREM_FANOUT),
        "segment_tokens": list(THEOREM_SEGMENTS),
        "output_tokens": THEOREM_OUTPUT,
        "insert_rule": THEOREM_RULE,
        "requests": len(requests),
        "arrival_order": [spec.request_id for spec in requests],
        "cache_tokens": capacity,
        "max_running": 1,
        "prompt_tokens": prompt_tokens,
        "edge_tokens_bound": bound,
        "optimal_hit_rate": ratio_mapping(
            Fraction(prompt_tokens - bound, prompt_tokens)
        ),
        "orders": rows,
    }


# The starvation case: hot requests share a 64-token prefix and add 8 tokens of
# their own. The cold request has 72 tokens that share nothing. Each request
# decodes 4 tokens. The cache holds 80 tokens, about one request, so the cold
# request evicts the hot prefix. The cold request arrives second.
STARVATION_PREFIX = 64
STARVATION_SUFFIX = 8
STARVATION_OUTPUT = 4
STARVATION_CACHE = 80
STARVATION_HOT = (2, 4, 8, 16)
STARVATION_RULE = "finish"
COLD_ID = "cold"


def starvation_requests(hot: int) -> tuple[RequestSpec, ...]:
    """Build the case with ``hot`` hot requests: hot-00, cold, hot-01, ..."""

    require(type(hot) is int and 1 <= hot <= 64, "hot must be an integer in [1, 64]")
    prefix = tuple(range(1000, 1000 + STARVATION_PREFIX))
    hots = [
        RequestSpec(
            f"hot-{k:02d}",
            prefix + tuple(2000 + 10 * k + i for i in range(STARVATION_SUFFIX)),
            tuple(4000 + 10 * k + i for i in range(STARVATION_OUTPUT)),
            None,
        )
        for k in range(hot)
    ]
    cold = RequestSpec(
        COLD_ID,
        tuple(range(3000, 3000 + STARVATION_PREFIX + STARVATION_SUFFIX)),
        tuple(range(5000, 5000 + STARVATION_OUTPUT)),
        None,
    )
    return (hots[0], cold, *hots[1:])


def starvation_mapping() -> list[dict[str, object]]:
    """Run the case for each count of hot requests, in both orders."""

    rows = []
    for hot in STARVATION_HOT:
        requests = starvation_requests(hot)
        for order in ORDERS:
            record = run_requests(
                requests,
                RadixSide(STARVATION_CACHE, STARVATION_RULE),
                workload="starvation",
                order=order,
                max_running=1,
            )
            rows.append(
                {
                    "hot_requests": hot,
                    "order": order,
                    "steps": record.steps,
                    "cold_wait_steps": record.waits[COLD_ID],
                    "max_wait_steps": record.max_wait_steps,
                    "hit_tokens": record.counts["hit_tokens"],
                    "computed_prefill_tokens": record.counts["computed_prefill_tokens"],
                    "hit_rate": ratio_mapping(record.hit_rate),
                }
            )
    return rows
