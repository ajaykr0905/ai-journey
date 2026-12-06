"""Simulate, compare, schedule and verify the Day 89 radix cache lab from one command line.

``simulate`` replays the worked example on the radix tree, one line for each
step: the hit, the split, the evicted leaves and the tree after the step.
Every step must keep every invariant and read the KV of a cold run, and the
replay checks five facts that the guide states.

``compare`` runs the five difference cases and the Day 87 workloads on the
Day 87 block cache and on the radix cache with each insert rule, at the
Day 87 cache sizes. ``--workload`` and ``--cache-tokens`` pick grid rows.

``schedule`` runs both orders on each radix rule with the declared token
costs, then the Theorem 3.1 batch and the starvation case.

With ``--output``, ``compare`` and ``schedule`` build the same sealed report
of the whole config, verify it independently and write it atomically,
never over the config or the Day 87 file. ``verify`` recomputes a report on
the CPU, optionally against the config that it must come from.

Exit codes: 0 success; 1 a run or a report failed its check; 2 usage errors,
unreadable or invalid inputs and refused outputs. The Day 73 to 82 labs use
3 for a host that lacks a runtime. No command here needs SGLang, vLLM, a GPU
or a network, so this lab never returns 3.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path

from .kernel_launch_io import canonical_json_bytes, write_atomic
from .kernel_metal_cli import _refuse_unusable_output
from .matmul_model_traffic import decimal_text
from .prefix_cache_workload import WORKLOAD_NAMES
from .radix_cache_compare import case_mappings, compare_runs
from .radix_cache_config import RadixCacheConfig, load_config, read_workloads
from .radix_cache_report import DIGEST_FIELD, build_report, seal_report
from .radix_cache_runs import RunRecord
from .radix_cache_schedule import (
    schedule_runs,
    starvation_mapping,
    theorem_mapping,
)
from .radix_cache_tree import (
    EXAMPLE_CAPACITY,
    EXAMPLE_INSERT_RULE,
    RadixAdmission,
    RadixCacheCheckError,
    RadixCacheError,
    RadixDecode,
    RadixRelease,
    edge_text,
    replay_example,
)
from .radix_cache_verify import (
    RadixCacheVerificationError,
    load_report,
    verify_report,
)

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
PROG = "ai-journey-radix-cache"
BOUNDARY = (
    "boundary simulated_on_cpu=true sglang=false vllm=false tokenizer=false "
    "gpu=false timed=false"
)
TIME_BOUNDARY = (
    "boundary times=declared-cost-model measured=false sglang=false vllm=false "
    "gpu=false timed=false"
)
# The facts of the worked example that the guide states.
EXAMPLE_FACTS = (
    ("time 7: chat 2 splits the system prompt off", 7, "splits", (("1-6", "11-14"),)),
    ("time 8: the LRU leaf goes, the held node stays", 8, "evicted", ("21-24",)),
    ("time 10: its parent is a leaf now and goes next", 10, "evicted", ("11-14",)),
    ("time 13: a fully cached prompt hits 9 of 10", 13, "hit_tokens", 9),
    ("time 15: the tree holds token 34 already", 15, "duplicate_tokens", 1),
)


def build_parser() -> argparse.ArgumentParser:
    """Define the four commands, with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Simulate an exact radix tree prefix cache on the CPU, compare it with "
            "the Day 87 block cache on the Day 87 workloads, schedule it by longest "
            "shared prefix or by arrival, and verify the sealed report. Nothing "
            "runs SGLang or vLLM, and nothing is timed."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "simulate", help="replay the worked example step by step", allow_abbrev=False
    )
    for name, text in (
        ("compare", "run the cases and the grid; --output also writes the report"),
        ("schedule", "run both orders; --output also writes the report"),
    ):
        command = commands.add_parser(name, help=text, allow_abbrev=False)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--workload", choices=WORKLOAD_NAMES)
        command.add_argument("--cache-tokens", type=int)
        command.add_argument("--output", type=Path)
    verify = commands.add_parser(
        "verify", help="recompute a sealed report on the CPU", allow_abbrev=False
    )
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--config", type=Path)
    return parser


def host_line(load_average: Callable[[], tuple[float, float, float]]) -> str:
    """Name the CPU host that ran the simulator, with its load averages."""

    loads = ",".join(f"{value:.2f}" for value in load_average())
    return (
        f"host machine={platform.machine()} python={platform.python_version()} "
        f"load_1m_5m_15m={loads} timed=false"
    )


def _list(values: Sequence[object]) -> str:
    return ",".join(str(value) for value in values) or "-"


def _evicted(result: object) -> list[str]:
    """Return the evicted edges of any step result, in order."""

    if type(result) is tuple:
        if result and type(result[0]) is RadixDecode:
            return [edge_text(edge) for one in result for edge in one.evicted]
        return [edge_text(edge) for edge in result]
    return [edge_text(edge) for edge in getattr(result, "evicted", ())]


def _splits(result: object) -> list[str]:
    return [
        f"{edge_text(s.upper)}|{edge_text(s.lower)}"
        for s in getattr(result, "splits", ())
    ]


def _fact(entry, field: str) -> object:
    if field == "evicted":
        return tuple(_evicted(entry.result))
    if field == "splits":
        return tuple(tuple(item.split("|")) for item in _splits(entry.result))
    return getattr(entry.result, field)


def simulate_lines() -> tuple[list[str], bool]:
    """Return one line per example step, the totals, and whether the facts hold."""

    try:
        manager, trace = replay_example()
    except RadixCacheError as error:
        raise RadixCacheCheckError(
            f"the example replay broke a check: {error}"
        ) from error
    lines = [
        f"simulate example=radix-tree cache_tokens={EXAMPLE_CAPACITY} "
        f"insert_rule={EXAMPLE_INSERT_RULE} steps={len(trace)}"
    ]
    for entry in trace:
        step, result = entry.step, entry.result
        head = f"step={step.time} op={step.operation} request={step.request_id or '-'}"
        if type(result) is RadixAdmission:
            body = (
                f"prompt_tokens={result.prompt_tokens} hit_tokens={result.hit_tokens} "
                f"computed_tokens={result.computed_tokens} "
                f"splits={_list(_splits(result))} evicted={_list(_evicted(result))}"
            )
        elif type(result) is RadixRelease:
            body = (
                f"inserted_tokens={result.inserted_tokens} "
                f"duplicate_tokens={result.duplicate_tokens} "
                f"splits={_list(_splits(result))}"
            )
        elif step.operation == "decode":
            body = f"decode_tokens={len(result)} evicted={_list(_evicted(result))}"
        else:
            body = f"count={step.count} evicted={_list(_evicted(result))}"
        lines.append(
            f"{head} {body} tree={entry.tree} free={entry.free_tokens} "
            f"evictable={entry.evictable_tokens} protected={entry.protected_tokens} "
            f"private={entry.private_tokens}"
        )
    stats = manager.stats()
    lines.append(
        f"totals prompt_tokens={stats.query_tokens} hit_tokens={stats.hit_tokens} "
        f"hit_rate={decimal_text(stats.hit_rate)} splits={stats.splits} "
        f"evicted_nodes={stats.evicted_nodes} evicted_tokens={stats.evicted_tokens} "
        f"duplicate_tokens={stats.duplicate_tokens} invariants=pass kv=cold-run-match"
    )
    by_time = {entry.step.time: entry for entry in trace}
    wrong = [
        name
        for name, time, field, value in EXAMPLE_FACTS
        if _fact(by_time[time], field) != value
    ]
    lines.append(
        f"example facts_matching={len(EXAMPLE_FACTS) - len(wrong)}/{len(EXAMPLE_FACTS)}"
        + "".join(f" mismatch={name!r}" for name in wrong)
    )
    return lines, not wrong


def _picked(arguments: argparse.Namespace) -> bool:
    return arguments.workload is not None or arguments.cache_tokens is not None


def _grid(arguments: argparse.Namespace):
    config = load_config(arguments.config)
    _, day87 = read_workloads(config, arguments.config.parent)
    grid = day87.grid
    if arguments.cache_tokens is not None and arguments.cache_tokens not in (
        grid.cache_tokens
    ):
        raise RadixCacheError(
            f"--cache-tokens must be one of {list(grid.cache_tokens)}"
        )
    return config, grid


def _simulated(run: Callable, *args: object) -> object:
    """Run one part of the simulator; a broken check there is a rejection."""

    try:
        return run(*args)
    except RadixCacheCheckError:
        raise
    except RadixCacheError as error:
        raise RadixCacheCheckError(f"a simulated run broke a check: {error}") from error


def _keep(record: RunRecord, arguments: argparse.Namespace) -> bool:
    return arguments.workload in (None, record.workload) and (
        arguments.cache_tokens in (None, record.cache_tokens)
    )


def compare_lines(arguments: argparse.Namespace) -> list[str]:
    """Run the cases and the grid; return one line per case and per picked run."""

    _, grid = _grid(arguments)
    lines = []
    for case in _simulated(case_mappings):
        sides = " ".join(
            f"{side['cache']}={_list(side['hit_tokens'])}" for side in case["sides"]
        )
        lines.append(
            f"case name={case['name']} block_size={case['block_size']} "
            f"cache_tokens={case['cache_tokens']} hit_tokens {sides}"
        )
    for record in _simulated(compare_runs, grid):
        if not _keep(record, arguments):
            continue
        counts = record.counts
        lines.append(
            f"compare workload={record.workload} cache_tokens={record.cache_tokens} "
            f"cache={record.cache} hit_rate={decimal_text(record.hit_rate, 3)} "
            f"saved_prefill_tokens={counts['hit_tokens']} "
            f"peak_used_slots={counts['peak_used_slots']} "
            f"peak_cached_tokens={counts['peak_cached_tokens']} "
            f"evicted_tokens={counts['evicted_tokens']} "
            f"admission_waits={record.admission_waits} steps={record.steps} "
            "kv=cold-run-match"
        )
    lines.append(BOUNDARY)
    return lines


def _seconds(value: Fraction) -> str:
    return decimal_text(value, 3)


def schedule_lines(arguments: argparse.Namespace) -> list[str]:
    """Run both orders, the theorem batch and the starvation case; return lines."""

    config, grid = _grid(arguments)
    costs = config.token_costs
    lines = []
    for record in _simulated(schedule_runs, grid):
        if not _keep(record, arguments):
            continue
        counts = record.counts
        seconds = costs.seconds(
            counts["computed_prefill_tokens"], counts["decode_tokens"]
        )
        lines.append(
            f"schedule workload={record.workload} cache_tokens={record.cache_tokens} "
            f"cache={record.cache} order={record.order} "
            f"hit_rate={decimal_text(record.hit_rate, 3)} "
            f"computed_prefill_tokens={counts['computed_prefill_tokens']} "
            f"simulated_seconds={_seconds(seconds)} "
            f"output_tokens_per_simulated_second="
            f"{decimal_text(counts['decode_tokens'] / seconds, 1)} "
            f"max_wait_steps={record.max_wait_steps} "
            f"total_wait_steps={record.total_wait_steps}"
        )
    theorem = _simulated(theorem_mapping)
    rows = {row["order"]: row for row in theorem["orders"]}
    lines.append(
        f"theorem requests={theorem['requests']} cache_tokens={theorem['cache_tokens']} "
        f"edge_tokens_bound={theorem['edge_tokens_bound']} "
        f"fcfs_computed={rows['fcfs']['computed_prefill_tokens']} "
        f"lspf_computed={rows['lspf']['computed_prefill_tokens']} "
        f"lspf_reaches_bound={str(rows['lspf']['reaches_bound']).lower()}"
    )
    for row in _simulated(starvation_mapping):
        lines.append(
            f"starvation hot_requests={row['hot_requests']} order={row['order']} "
            f"cold_wait_steps={row['cold_wait_steps']} hit_tokens={row['hit_tokens']} "
            f"steps={row['steps']}"
        )
    lines.append(
        "costs prefill_microseconds_per_token="
        f"{config.costs[0].value} decode_microseconds_per_token="
        f"{config.costs[1].value} status=declared"
    )
    lines.append(TIME_BOUNDARY)
    return lines


def summary_line(prefix: str, report: Mapping[str, object]) -> str:
    """Return the one line that names a verified report and its counts."""

    summary = report["summary"]
    waits = summary["cold_wait_steps"]
    return (
        f"{prefix}={report[DIGEST_FIELD]} config={report['config']['name']} "
        f"compare_runs={summary['compare_runs']} cold_kv_matches="
        f"{summary['compare_runs_matching_cold_kv']}/{summary['compare_runs']} "
        f"schedule_runs={summary['schedule_runs']} "
        f"theorem_lspf_bound={str(summary['theorem_reaches_bound']['lspf']).lower()} "
        f"cold_wait_fcfs={_list(waits['fcfs'])} cold_wait_lspf={_list(waits['lspf'])} "
        "simulated_on_cpu=true sglang=false vllm=false gpu=false timed=false"
    )


def _write_report(path: Path, output: Path) -> str:
    """Build, verify and write the sealed report; return its summary line."""

    config = load_config(path)
    protected = (path, path.parent / config.workloads.file)
    for item in protected:
        _refuse_unusable_output(output, item)
    reference, _ = read_workloads(config, path.parent)
    report = seal_report(_simulated(build_report, config, reference))
    verify_report(report, config=config, reference=reference)
    write_atomic(output, canonical_json_bytes(report) + b"\n", protected=protected)
    return summary_line("radix_cache_report", report)


def _verified(arguments: argparse.Namespace) -> list[str]:
    config: RadixCacheConfig | None = None
    reference = None
    if arguments.config is not None:
        config = load_config(arguments.config)
        reference, _ = read_workloads(config, arguments.config.parent)
    report = load_report(arguments.report, config=config, reference=reference)
    return [summary_line("verified_radix_cache", report)]


def main(
    argv: Sequence[str] | None = None,
    *,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
) -> int:
    """Run one command and return its exit code; the keyword is for tests."""

    arguments = build_parser().parse_args(argv)
    loads = load_average or os.getloadavg
    passed = True
    try:
        if arguments.command == "simulate":
            lines, passed = simulate_lines()
            lines.append(host_line(loads))
        elif arguments.command == "verify":
            lines = _verified(arguments)
        else:
            if arguments.output is not None and _picked(arguments):
                raise RadixCacheError(
                    "--output writes the whole report: drop --workload and "
                    "--cache-tokens"
                )
            make = compare_lines if arguments.command == "compare" else schedule_lines
            lines = make(arguments)
            lines.append(host_line(loads))
            if arguments.output is not None:
                lines.append(_write_report(arguments.config, arguments.output))
    except (RadixCacheCheckError, RadixCacheVerificationError) as error:
        # A simulated run of the build or a report failed its check.
        print(f"radix cache {arguments.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (OSError, TypeError, ValueError) as error:
        print(f"radix cache {arguments.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    for line in lines:
        print(line)
    return EXIT_OK if passed else EXIT_REJECTED


if __name__ == "__main__":
    raise SystemExit(main())
