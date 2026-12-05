"""Simulate, model and verify the Day 86 paged KV lab from one command line.

``simulate --example NAME`` replays one worked example on the block manager
and prints each operation, its result, the block table of every sequence,
the free lists, and at the end the words in each block. ``simulate --set
KEY`` runs the first ``--requests`` requests of a length set FCFS on the
declared pool, prints each preemption and each return, and checks that
every finished sequence reads back through its table.

``waste`` loads the declared config and prints the step-by-step KV bytes of
a token, the units of the budget, the batch of each length set and scheme
with its used, reserved, internal, external and free shares and MiB, Figure
3, and the declared paper values beside them.
With ``--output``, it also builds the sealed report, verifies it and writes
it atomically, never over the config.

``verify`` recomputes a report on the CPU, optionally against the config
that it must come from.

Exit codes: 0 success; 1 a report failed verification or a run read back a
wrong sequence; 2 usage errors, unreadable or invalid inputs and refused
outputs. The Day 73 to 82 Metal labs use 3 for a host that lacks a runtime.
No command here needs vLLM, a GPU or a network, so this lab never returns 3.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path

from .kernel_launch_io import canonical_json_bytes, paths_alias, write_atomic
from .matmul_model_traffic import decimal_text
from .paged_kv_blocks import MAX_BLOCK_SIZE, PoolConfig, require_int
from .paged_kv_config import PagedKVConfig, load_config
from .paged_kv_examples import EXAMPLES, example, run_example
from .paged_kv_report import DIGEST_FIELD, build_report, seal_report
from .paged_kv_scheduler import MODES, FcfsScheduler, SchedulerError
from .paged_kv_verify import PagedKVVerificationError, load_report, verify_report
from .paged_kv_waste import derivation, figure_3, waste_table
from .paged_kv_workload import length_sets, scheduler_requests

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
PROG = "ai-journey-paged-kv"
SET_KEYS = ("sharegpt-mean", "sharegpt-synthetic", "alpaca-mean", "alpaca-synthetic")
BOUNDARY_LINE = (
    "model=declared measured=false vllm=false paged_attention_kernel=false "
    "gpu=false cuda=false timed=false"
)


def build_parser() -> argparse.ArgumentParser:
    """Define the ``simulate``, ``waste`` and ``verify`` commands, no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Replay the paged KV block manager of the PagedAttention paper on the "
            "CPU, run it FCFS with preemption, model KV waste from declared "
            "inputs, and verify the sealed report. Nothing runs vLLM or a GPU, "
            "and nothing is timed."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser(
        "simulate",
        help="replay one worked example, or run one length set FCFS",
        allow_abbrev=False,
    )
    source = simulate.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", choices=tuple(item.name for item in EXAMPLES))
    source.add_argument("--set", choices=SET_KEYS)
    simulate.add_argument("--config", type=Path)
    simulate.add_argument("--requests", type=int, default=96)
    simulate.add_argument("--mode", choices=MODES, default=MODES[0])
    simulate.add_argument("--block-size", type=int)
    simulate.add_argument("--gpu-blocks", type=int)
    simulate.add_argument("--cpu-blocks", type=int)
    waste = commands.add_parser(
        "waste",
        help="print the declared waste model; --output also writes the report",
        allow_abbrev=False,
    )
    waste.add_argument("--config", type=Path, required=True)
    waste.add_argument("--output", type=Path)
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


def _entries(table: Mapping[str, object]) -> str:
    cells = [
        f"{entry['logical']}->{entry['physical']}({entry['filled']})"
        for entry in table["entries"]
    ]
    return " ".join(cells) if cells else "none"


def _result(result: object) -> str:
    if isinstance(result, dict):
        return (
            f"position={result['position']} physical={result['physical']} "
            f"allocated={result['allocated']} copied_from={result['copied_from']}"
        )
    if result and isinstance(result[0], list):
        return "pairs=" + ",".join(f"{a}->{b}" for a, b in result)
    return "blocks=" + (",".join(str(block) for block in result) or "none")


def example_lines(name: str) -> list[str]:
    """Return each step of one example, then the words in each used block."""

    item = example(name)
    manager, steps = run_example(item)
    vocabulary = item.vocabulary()
    pool = item.pool
    lines = [
        f"example name={item.name} block_size={pool.block_size} "
        f"gpu_blocks={pool.gpu_blocks} cpu_blocks={pool.cpu_blocks} "
        f"free_order={','.join(str(block) for block in pool.order())} "
        f"figure=\"{item.figure}\""
    ]
    for step in steps:
        operation = step["operation"]
        words = " ".join(operation["words"])
        names = ",".join(operation["names"])
        lines.append(
            f"step={step['step']} op={operation['kind']} target={operation['target']}"
            + (f' words="{words}"' if words else "")
            + (f" names={names}" if names else "")
            + f" {_result(step['result'])}"
            + f" free={','.join(str(block) for block in step['free_list']) or 'none'}"
        )
        for table in step["tables"]:
            lines.append(
                f"  table sequence={table['sequence']} location={table['location']} "
                f"tokens={table['tokens']} blocks={_entries(table)}"
            )
    for block in range(pool.gpu_blocks):
        if manager.refcount(block):
            text = " ".join(vocabulary[token] for token in manager.block_slots(block))
            lines.append(
                f'block {block} refcount={manager.refcount(block)} words="{text}"'
            )
    used, unshared = manager.sharing()
    lines.append(f"sharing used_blocks={used} unshared_blocks={unshared}")
    return lines


def _pool(arguments: argparse.Namespace, config: PagedKVConfig) -> PoolConfig:
    """Use the declared pool unless an option names a size; refuse a size of 0.

    Each option is compared with None, so ``--block-size 0`` fails instead of
    falling back to the default, and no size of 0 reaches a division.
    """

    block_size = arguments.block_size
    if block_size is None:
        block_size = config.default_block_size.value
    require_int(block_size, "--block-size", 1, MAX_BLOCK_SIZE)
    gpu_blocks = arguments.gpu_blocks
    if gpu_blocks is None:
        gpu_blocks = config.kv_budget_bytes // (block_size * config.kv_bytes_per_token)
    cpu_blocks = gpu_blocks if arguments.cpu_blocks is None else arguments.cpu_blocks
    return PoolConfig(block_size, gpu_blocks, cpu_blocks=cpu_blocks)


def run_lines(arguments: argparse.Namespace) -> list[str]:
    """Run one length set FCFS and return its preemption events and totals."""

    if arguments.config is None:
        raise ValueError("simulate --set needs --config")
    config = load_config(arguments.config)
    sets = {item.key: item for item in length_sets(config)}
    shapes = sets[arguments.set].shapes
    if not 1 <= arguments.requests <= len(shapes):
        raise ValueError(f"--requests must be in [1, {len(shapes)}]")
    pool = _pool(arguments, config)
    scheduler = FcfsScheduler(
        pool, scheduler_requests(shapes[: arguments.requests]), arguments.mode
    )
    lines = [
        f"run set={arguments.set} requests={arguments.requests} "
        f"mode={arguments.mode} block_size={pool.block_size} "
        f"gpu_blocks={pool.gpu_blocks} cpu_blocks={pool.cpu_blocks} arrival_step=0"
    ]
    while not scheduler.done:
        number = scheduler.step_count
        for event in scheduler.step():
            if event["event"] in ("preempt", "swap_in", "restore"):
                blocks = len(event.get("pairs", event.get("blocks", [])))
                mode = f" mode={event['mode']}" if "mode" in event else ""
                lines.append(
                    f"event step={number} {event['event']} group={event['group']}"
                    f"{mode} blocks={blocks}"
                )
    scheduler.manager.check()
    summary = scheduler.summary()
    share = Fraction(summary.filled_slot_steps, summary.allocated_slot_steps)
    lines.append(
        f"summary steps={summary.steps} "
        f"verified={summary.verified_sequences}/{summary.sequences} "
        f"admissions={summary.admissions} swap_outs={summary.swap_outs} "
        f"swap_ins={summary.swap_ins} recomputes={summary.recomputes} "
        f"swapped_out_blocks={summary.swapped_out_blocks} "
        f"recomputed_tokens={summary.recomputed_tokens} copies={summary.copies} "
        f"peak_gpu_blocks={summary.peak_gpu_blocks} "
        f"peak_cpu_blocks={summary.peak_cpu_blocks} "
        f"slot_utilization={decimal_text(share)}"
    )
    if summary.verified_sequences != summary.sequences:
        raise SchedulerError("a run lost a sequence")
    return lines


def _percent(mapping: Mapping[str, object]) -> str:
    share = Fraction(mapping["numerator"], mapping["denominator"])
    return decimal_text(share * 100, 2) + "%"


def _mib(mapping: Mapping[str, object]) -> str:
    """Write exact average bytes in MiB of 2**20 bytes, rounded to 0.1."""

    value = Fraction(mapping["numerator"], mapping["denominator"])
    return decimal_text(value / (1 << 20), 1)


def waste_lines(config: PagedKVConfig) -> list[str]:
    """Return the derivation, the units, the waste rows and the paper values."""

    steps = derivation(config)
    token = steps["kv_bytes_per_token"]
    request = steps["max_request"]
    budget = steps["budget"]
    lines = [
        f"derive model={steps['model']} kv_bytes_per_token = 2 x {token['layers']} "
        f"layers x {token['attention_heads']} heads x {token['head_dim']} head_dim x "
        f"{token['bytes_per_element']} bytes = {token['bytes']} "
        f"({token['kib']['decimal']} KiB)",
        f"derive max_request = {request['tokens']} tokens x {token['bytes']} = "
        f"{request['bytes']} bytes ({request['gib']['decimal']} GiB)",
        f"derive budget gpu={budget['gpu']} kv_cache={budget['kv_cache_gib']} GiB = "
        f"{budget['bytes']} bytes = {budget['slots']} slots + "
        f"{budget['slot_tail_bytes']} bytes",
    ]
    for unit in steps["units"]:
        lines.append(
            f"unit scheme={unit['scheme']} unit_bytes={unit['unit_bytes']} "
            f"units={unit['units']} external_bytes={unit['external_bytes']}"
        )
    for row in waste_table(config):
        shares = " ".join(
            f"{name}={_percent(value)}" for name, value in row["shares"].items()
        )
        sizes = " ".join(
            f"{name}_mib={_mib(value)}" for name, value in row["average_bytes"].items()
        )
        lines.append(
            f"waste set={row['set']} scheme={row['scheme']} batch={row['batch']} "
            f"limited_by={row['limited_by']} {shares} {sizes}"
        )
    for item in figure_3():
        lines.append(
            f"figure3 request={item['request']} chunk={item['chunk_tokens']} "
            f"used={item['used']} reserved={item['reserved']} "
            f"internal={item['internal']}"
        )
    for reference in config.references:
        for row, cells in reference.values.items():
            values = " ".join(f"{name}={value}" for name, value in cells.items())
            lines.append(
                f'reference where="{reference.where}" row={row} {values} '
                f"status={reference.status}"
            )
    lines.append(BOUNDARY_LINE)
    return lines


def summary_line(prefix: str, report: Mapping[str, object]) -> str:
    """Return the one line that names a verified report and its counts."""

    summary = report["summary"]
    return (
        f"{prefix}={report[DIGEST_FIELD]} config={report['config']['name']} "
        f"examples={summary['examples']} example_steps={summary['example_steps']} "
        f"runs={summary['simulated_runs']} "
        f"verified_sequences={summary['verified_sequences']}/"
        f"{summary['simulated_requests']} preemptions={summary['preemptions']} "
        f"waste_rows={len(report['waste'])} {BOUNDARY_LINE}"
    )


def _refuse_unusable_output(output: Path, config: Path) -> None:
    """Refuse an output path that the atomic writer would refuse, before any work.

    The checks are those of the Metal labs, but their copy is in
    ``kernel_metal_cli``, which imports numpy. This lab needs no GPU, so its
    commands import no Metal module, numpy or torch. An output fails if it
    aliases the config or is a symlink, directory or other non-regular file.
    It also fails if its nearest existing ancestor is not a writable
    directory.
    """

    if paths_alias(output, config):
        raise ValueError("report output must not alias the config")
    if output.is_symlink() or (output.exists() and not output.is_file()):
        raise ValueError("report output must be a regular non-symlink file")
    ancestor = output.parent
    # A dangling or looping link stops the walk too, then fails is_dir.
    while not (ancestor.exists() or ancestor.is_symlink()):
        if ancestor.parent == ancestor:
            break
        ancestor = ancestor.parent
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        raise ValueError("report output must be inside a writable directory")


def _waste(arguments: argparse.Namespace) -> list[str]:
    if arguments.output is not None:
        # Refuse a bad output before any work, then write only a verified report.
        _refuse_unusable_output(arguments.output, arguments.config)
    config = load_config(arguments.config)
    lines = waste_lines(config)
    if arguments.output is not None:
        report = seal_report(build_report(config))
        verify_report(report, config=config)
        write_atomic(
            arguments.output,
            canonical_json_bytes(report) + b"\n",
            protected=(arguments.config,),
        )
        lines.append(summary_line("paged_kv_report", report))
    return lines


def main(
    argv: Sequence[str] | None = None,
    *,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
) -> int:
    """Run one command and return its exit code; the keyword is for tests."""

    arguments = build_parser().parse_args(argv)
    loads = load_average or os.getloadavg
    try:
        if arguments.command == "simulate":
            if arguments.example is not None:
                lines = example_lines(arguments.example)
            else:
                lines = run_lines(arguments)
            lines.append(host_line(loads))
        elif arguments.command == "waste":
            lines = _waste(arguments)
        else:
            config = arguments.config
            bound = None if config is None else load_config(config)
            report = load_report(arguments.report, config=bound)
            lines = [summary_line("verified_paged_kv", report)]
    except (PagedKVVerificationError, SchedulerError) as error:
        # A report failed its check, or a run read back a wrong sequence.
        print(f"paged-kv {arguments.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (OSError, TypeError, ValueError) as error:
        print(f"paged-kv {arguments.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    for line in lines:
        print(line)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
