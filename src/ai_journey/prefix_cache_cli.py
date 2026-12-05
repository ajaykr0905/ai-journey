"""Simulate, run, model and verify the Day 87 prefix cache lab from one command line.

``simulate`` replays the example of the vLLM design page "Automatic Prefix
Caching" (block size 4, 10 blocks) and two lab steps, and prints every
stage of the KV cache lifecycle: the hits, the new and evicted blocks, the
block table and the free queue after each step. Every step must keep every
invariant and read the same KV stand-ins as a cold run.

``workload`` runs the seeded synthetic workloads of the config on every
block size and cache size, or on the ones that the options pick, and prints
the hit rate, the prefill tokens saved and the peak blocks of each run.

``disaggregate`` prints the disaggregated prefill and decode model of the
config. It is a model on declared inputs: no GPU, NVLink or InfiniBand link
ran, and no vLLM server took part.

With ``--output``, ``workload`` and ``disaggregate`` build the same sealed
report of the whole config, verify it independently and write it
atomically, never over the config or a file that it references. ``verify``
recomputes a report on the CPU, optionally against the config that it must
come from and the files beside that config.

Exit codes: 0 success; 1 a run or a report failed its check; 2 usage errors,
unreadable or invalid inputs and refused outputs. The Day 73 to 82 labs use
3 for a host that lacks a runtime. No command here needs vLLM, a GPU or a
network, so this lab never returns 3.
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
from .prefix_cache_blocks import PrefixCacheError
from .prefix_cache_config import PrefixCacheConfig, load_config
from .prefix_cache_disagg import LINKS, load_inputs, model_cells, read_references
from .prefix_cache_lifecycle import (
    DESIGN_BLOCK_SIZE,
    DESIGN_BLOCKS,
    Admission,
    Release,
    replay_design_example,
)
from .prefix_cache_report import (
    DIGEST_FIELD,
    PrefixCacheCheckError,
    build_report,
    seal_report,
)
from .prefix_cache_verify import (
    PrefixCacheVerificationError,
    load_report,
    verify_report,
)
from .prefix_cache_workload import WORKLOAD_NAMES, cold_kv_sha256, run_workload

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
PROG = "ai-journey-prefix-cache"
CACHE_BOUNDARY = (
    "boundary simulated_on_cpu=true vllm=false tokenizer=false gpu=false timed=false"
)
MODEL_BOUNDARY = (
    "boundary model=declared measured=false vllm=false gpu=false nvlink=false "
    "infiniband=false timed=false"
)
# What the design page states about its example, pinned from the page text.
PAGE_FACTS = (
    ("time 3: request 1 hits 8 tokens", 3, "hit_tokens", 8),
    ("time 4: blocks 4, 3 and 2 join the queue", 4, "freed", (4, 3, 2)),
    ("time 5: the free queue", 5, "free_queue", (7, 8, 9, 4, 3, 2, 6, 5, 1, 0)),
    ("time 6: the blocks of request 2", 6, "table", (0, 1, 2, 7, 8, 9, 4, 3)),
    ("time 6: block 3 is evicted", 6, "evicted", (3,)),
)


def build_parser() -> argparse.ArgumentParser:
    """Define the four commands, with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Simulate vLLM-style automatic prefix caching exactly on the CPU, run "
            "seeded synthetic workloads on it, model disaggregated prefill on "
            "declared A100, H100, NVLink and InfiniBand inputs, and verify the "
            "sealed report. Nothing runs vLLM, and nothing is timed."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "simulate",
        help="replay the vLLM design page example stage by stage",
        allow_abbrev=False,
    )
    workload = commands.add_parser(
        "workload",
        help="run the workloads of the config; --output also writes the report",
        allow_abbrev=False,
    )
    workload.add_argument("--config", type=Path, required=True)
    workload.add_argument("--workload", choices=WORKLOAD_NAMES)
    workload.add_argument("--block-size", type=int)
    workload.add_argument("--cache-tokens", type=int)
    workload.add_argument("--output", type=Path)
    model = commands.add_parser(
        "disaggregate",
        help="print the disaggregation model; --output also writes the report",
        allow_abbrev=False,
    )
    model.add_argument("--config", type=Path, required=True)
    model.add_argument("--output", type=Path)
    verify = commands.add_parser(
        "verify",
        help="recompute a sealed report on the CPU",
        allow_abbrev=False,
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


def _ids(values: Sequence[int]) -> str:
    return ",".join(str(value) for value in values) or "-"


def _fact(entry, field: str) -> object:
    if field == "free_queue":
        return entry.free_queue
    if field == "table":
        return entry.table(entry.step.request_id)
    return getattr(entry.result, field)


def simulate_lines() -> tuple[list[str], bool]:
    """Return one line per design step, the totals, and whether the page facts hold.

    The replay checks every invariant and the cold-run KV after each step, so
    a failure there is a failed check, not an invalid input.
    """

    try:
        manager, trace = replay_design_example()
    except PrefixCacheError as error:
        raise PrefixCacheCheckError(
            f"the design replay broke a check: {error}"
        ) from error
    lines = [
        f"simulate example=vllm-design-page block_size={DESIGN_BLOCK_SIZE} "
        f"blocks={DESIGN_BLOCKS} steps={len(trace)} "
        f"from_page={sum(entry.step.from_page for entry in trace)}"
    ]
    for entry in trace:
        step, result = entry.step, entry.result
        head = (
            f"step={step.time} from_page={str(step.from_page).lower()} "
            f"op={step.operation} request={step.request_id or '-'}"
        )
        if type(result) is Admission:
            body = (
                f"prompt_tokens={result.prompt_tokens} "
                f"hit_blocks={_ids(result.hit_blocks)} hit_tokens={result.hit_tokens} "
                f"new_blocks={_ids(result.new_blocks)} "
                f"evicted={_ids(result.evicted)} cached={_ids(result.cached)}"
            )
        elif type(result) is Release:
            body = f"released={_ids(result.order)} freed={_ids(result.freed)}"
        elif step.operation == "decode":
            body = (
                f"decode_tokens={len(result)} "
                f"new_blocks={_ids([one.block for one in result if one.allocated])} "
                f"cached={_ids([one.block for one in result if one.cached])}"
            )
        else:
            body = f"count={step.count} evicted={_ids(result)}"
        lines.append(
            f"{head} {body} table={_ids(entry.table(step.request_id))} "
            f"free={_ids(entry.free_queue)} cached_free={_ids(entry.cached_free)}"
        )
    stats = manager.stats()
    lines.append(
        f"totals prompt_tokens={stats.query_tokens} hit_tokens={stats.hit_tokens} "
        f"computed_prefill_tokens={stats.computed_prefill_tokens} "
        f"hit_rate={decimal_text(stats.hit_rate)} evictions={stats.evictions} "
        f"peak_used_blocks={stats.peak_used_blocks} invariants=pass kv=cold-run-match"
    )
    by_time = {entry.step.time: entry for entry in trace}
    wrong = [
        name
        for name, time, field, value in PAGE_FACTS
        if _fact(by_time[time], field) != value
    ]
    lines.append(
        f"page facts_matching={len(PAGE_FACTS) - len(wrong)}/{len(PAGE_FACTS)}"
        + "".join(f" mismatch={name!r}" for name in wrong)
    )
    return lines, not wrong


def _picked(arguments: argparse.Namespace) -> bool:
    return any(
        value is not None
        for value in (arguments.workload, arguments.block_size, arguments.cache_tokens)
    )


def workload_lines(
    config: PrefixCacheConfig, arguments: argparse.Namespace
) -> tuple[list[str], bool]:
    """Run the picked workloads and sizes; return one line per run and the check."""

    grid = config.grid
    sizes = (
        grid.block_sizes if arguments.block_size is None else (arguments.block_size,)
    )
    caches = (
        grid.cache_tokens
        if arguments.cache_tokens is None
        else (arguments.cache_tokens,)
    )
    for value, allowed, name in (
        (arguments.block_size, grid.block_sizes, "--block-size"),
        (arguments.cache_tokens, grid.cache_tokens, "--cache-tokens"),
    ):
        if value is not None and value not in allowed:
            raise PrefixCacheError(f"{name} must be one of {list(allowed)}")
    lines, passed = [], True
    for workload in grid.workloads:
        if arguments.workload not in (None, workload.name):
            continue
        requests = workload.build(grid.seed, grid.vocab_size)
        cold = cold_kv_sha256(requests)
        for size in sizes:
            for tokens in caches:
                result = run_workload(
                    requests,
                    workload=workload.name,
                    block_size=size,
                    cache_tokens=tokens,
                    max_running=grid.max_running,
                )
                stats = result.stats
                matches = result.kv_sha256 == cold
                passed = passed and matches
                lines.append(
                    f"workload name={workload.name} block_size={size} "
                    f"cache_tokens={tokens} cache_blocks={result.cache_blocks} "
                    f"requests={stats.requests} prompt_tokens={stats.query_tokens} "
                    f"hit_tokens={stats.hit_tokens} "
                    f"hit_rate={decimal_text(stats.hit_rate)} "
                    f"computed_prefill_tokens={stats.computed_prefill_tokens} "
                    f"peak_used_blocks={stats.peak_used_blocks} "
                    f"peak_used_tokens={stats.peak_used_blocks * size} "
                    f"peak_logical_blocks={stats.peak_logical_blocks} "
                    f"evictions={stats.evictions} duplicates={stats.duplicates} "
                    f"admission_waits={result.admission_waits} steps={result.steps} "
                    f"kv={'cold-run-match' if matches else 'MISMATCH'}"
                )
    lines.append(CACHE_BOUNDARY)
    return lines, passed


def _ms(value: Fraction) -> str:
    return decimal_text(value * 1000, 3)


def model_lines(config: PrefixCacheConfig, base: Path) -> list[str]:
    """Return one line per model cell and the boundary line."""

    inputs, _ = load_inputs(config, base)
    lines = []
    for cell in model_cells(inputs):
        links = " ".join(
            f"{name}_kv_ms={_ms(cell.link(name).kv_move_seconds)} "
            f"{name}_share={decimal_text(cell.link(name).link_share, 3)} "
            f"{name}={cell.link(name).verdict}"
            for name in LINKS
        )
        lines.append(
            f"disaggregate device={cell.device} prompt={cell.prompt_tokens} "
            f"output={cell.output_tokens} streams={cell.decode_streams} "
            f"prefill_ms={_ms(cell.prefill_seconds)} "
            f"decode_step_ms={_ms(cell.decode_seconds)} "
            f"colocated_step_ms={_ms(cell.colocated_seconds)} "
            f"interference_removed_ms={_ms(cell.interference_removed_seconds)} "
            f"tail_itl_unchunked_ms={_ms(cell.tail_itl_unchunked_seconds)} "
            f"prefill_gpus={decimal_text(cell.prefill_gpus, 3)} {links}"
        )
    lines.append(MODEL_BOUNDARY)
    return lines


def summary_line(prefix: str, report: Mapping[str, object]) -> str:
    """Return the one line that names a verified report and its counts."""

    summary = report["summary"]
    verdicts = summary["verdicts"]
    counts = " ".join(
        f"{link}={verdicts[link]['disaggregate']}/{verdicts[link]['link-bound']}/"
        f"{verdicts[link]['colocate']}"
        for link in LINKS
    )
    return (
        f"{prefix}={report[DIGEST_FIELD]} config={report['config']['name']} "
        f"runs={summary['runs']} cold_kv_matches={summary['runs_matching_cold_kv']}/"
        f"{summary['runs']} cells={summary['cells']} "
        f"verdicts_disaggregate_linkbound_colocate {counts} "
        "simulated_on_cpu=true vllm=false gpu=false timed=false"
    )


def _references(config: PrefixCacheConfig, base: Path) -> tuple[Path, ...]:
    return tuple(base / item.file for item in config.disaggregation.references)


def _write_report(path: Path, output: Path) -> str:
    """Build, verify and write the sealed report; return its summary line."""

    config = load_config(path)
    protected = (path, *_references(config, path.parent))
    for item in protected:
        _refuse_unusable_output(output, item)
    references = read_references(config.disaggregation, path.parent)
    report = seal_report(build_report(config, references))
    verify_report(report, config=config, references=references)
    write_atomic(output, canonical_json_bytes(report) + b"\n", protected=protected)
    return summary_line("prefix_cache_report", report)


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
        elif arguments.command == "workload":
            if arguments.output is not None and _picked(arguments):
                raise PrefixCacheError(
                    "--output writes the whole grid: drop --workload, --block-size "
                    "and --cache-tokens"
                )
            config = load_config(arguments.config)
            lines, passed = workload_lines(config, arguments)
            lines.append(host_line(loads))
            if arguments.output is not None and passed:
                lines.append(_write_report(arguments.config, arguments.output))
        elif arguments.command == "disaggregate":
            config = load_config(arguments.config)
            lines = model_lines(config, arguments.config.parent)
            if arguments.output is not None:
                lines.append(_write_report(arguments.config, arguments.output))
        else:
            config = references = None
            if arguments.config is not None:
                config = load_config(arguments.config)
                _, references = load_inputs(config, arguments.config.parent)
            report = load_report(arguments.report, config=config, references=references)
            lines = [summary_line("verified_prefix_cache", report)]
    except (PrefixCacheCheckError, PrefixCacheVerificationError) as error:
        # A simulated run of the build or a report failed its check.
        print(f"prefix cache {arguments.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (OSError, TypeError, ValueError) as error:
        print(f"prefix cache {arguments.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    for line in lines:
        print(line)
    return EXIT_OK if passed else EXIT_REJECTED


if __name__ == "__main__":
    raise SystemExit(main())
