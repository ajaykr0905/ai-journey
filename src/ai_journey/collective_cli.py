"""Simulate, model and verify the Day 83 all-reduce lab from one command line.

``simulate`` builds one ring, tree or double tree schedule for n ranks and S
elements, prints each step (which rank sends which chunk to which rank, with
its bytes) and the per-step critical bytes, runs it on seeded int64 inputs,
and compares every rank with ``numpy.sum`` and the counts with the closed
forms of ``collective_cost``.

``model`` loads the declared config and prints the predicted time and busbw
of each algorithm for each system, node count and message size, and the
crossover sizes. With ``--output``, it also builds the sealed report,
verifies it and writes it atomically, never over the config. The table is a
model: no NCCL, GPU, NVLink, NVSwitch or InfiniBand link took part.

``verify`` recomputes a report on the CPU, optionally against the config that
it must come from.

Exit codes: 0 success; 1 a run or a report failed its check; 2 usage errors,
unreadable or invalid inputs and refused outputs. The Day 73 to 82 labs use
3 for a host that lacks a runtime. No command here needs NCCL, a GPU or a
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

import numpy

from .collective_config import CollectiveModelConfig, load_config
from .collective_cost import cost_counts, crossover
from .collective_double_tree import double_tree_schedule, tree_roles
from .collective_metrics import gigabytes
from .collective_report import (
    DIGEST_FIELD,
    CollectiveCheckError,
    build_report,
    seal_report,
)
from .collective_ring import ring_schedule
from .collective_schedule import check_allreduce
from .collective_topology import fastest, placements, predict_message
from .collective_tree import tree_schedule
from .collective_verify import (
    CollectiveVerificationError,
    load_report,
    verify_report,
)
from .kernel_launch_io import canonical_json_bytes, write_atomic
from .kernel_metal_cli import _refuse_unusable_output
from .matmul_model_traffic import decimal_text

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
PROG = "ai-journey-collective"
BUILDERS = {
    "ring": ring_schedule,
    "tree": tree_schedule,
    "double_tree": double_tree_schedule,
}
BOUNDARY_LINE = (
    "model=declared measured=false nccl=false gpu=false nvlink=false "
    "infiniband=false timed=false"
)


def build_parser() -> argparse.ArgumentParser:
    """Define the ``simulate``, ``model`` and ``verify`` commands, no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Simulate ring, tree and double tree all-reduce steps exactly on the "
            "CPU, model their time on declared NVLink and InfiniBand inputs, and "
            "verify the sealed report. Nothing runs NCCL, and nothing is timed."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser(
        "simulate",
        help="print every step of one schedule and check it against numpy.sum",
        allow_abbrev=False,
    )
    simulate.add_argument("--algorithm", choices=tuple(BUILDERS), required=True)
    simulate.add_argument("--ranks", type=int, required=True)
    simulate.add_argument("--elements", type=int, required=True)
    simulate.add_argument("--element-bytes", type=int, default=4)
    simulate.add_argument("--seed", type=int, default=83)
    model = commands.add_parser(
        "model",
        help="print the declared topology model; --output also writes the report",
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
        f"numpy={numpy.__version__} load_1m_5m_15m={loads} timed=false"
    )


def _transfer(item: Mapping[str, object]) -> str:
    return (
        f"{item['source']}->{item['destination']}:chunk{item['chunk']}"
        f"[{item['start']}:{item['stop']}]:{item['bytes']}B:{item['operation']}"
    )


def simulate_lines(arguments: argparse.Namespace) -> tuple[list[str], bool]:
    """Return the lines of one simulated schedule and whether it passed."""

    schedule = BUILDERS[arguments.algorithm](
        arguments.ranks, arguments.elements, arguments.element_bytes
    )
    check = check_allreduce(schedule, arguments.seed)
    counts = schedule.counts()
    formula = cost_counts(
        schedule.algorithm, schedule.ranks, schedule.elements, schedule.element_bytes
    )
    chunks = ",".join(f"{chunk.start}:{chunk.stop}" for chunk in schedule.chunks)
    lines = [
        f"simulate algorithm={schedule.algorithm} ranks={schedule.ranks} "
        f"elements={schedule.elements} element_bytes={schedule.element_bytes} "
        f"seed={arguments.seed} chunks={chunks}"
    ]
    if schedule.algorithm == "double_tree":
        roles = tree_roles(schedule.ranks)
        lines.append(
            f"trees first_nodes={list(roles.first_nodes)} "
            f"second_nodes={list(roles.second_nodes)} "
            f"nodes_in_both={list(roles.nodes_in_both)}"
        )
    for step in schedule.steps_mapping():
        lines.append(
            f"step={step['step']} phase={step['phase']} "
            f"critical_bytes={step['critical_bytes']} transfers="
            + ",".join(_transfer(item) for item in step["transfers"])
        )
    matches = (formula.steps, formula.critical_bytes) == (
        counts.steps,
        counts.critical_bytes,
    )
    lines.append(
        f"counts steps={counts.steps} critical_bytes={counts.critical_bytes} "
        f"formula_steps={formula.steps} "
        f"formula_critical_bytes={formula.critical_bytes} "
        f"total_bytes={counts.total_bytes} "
        f"max_rank_sent_bytes={counts.max_rank_sent_bytes} links={counts.links} "
        f"formula={'match' if matches else 'mismatch'}"
    )
    lines.append(
        f"check ranks_matching_sum={check.ranks_matching_sum}/{schedule.ranks} "
        f"contributions_exact={str(check.contributions_exact).lower()} "
        f"sum_sha256={check.sum_sha256} "
        f"numpy_sum={'match' if check.passed else 'mismatch'}"
    )
    return lines, check.passed and matches


def _us(value: Fraction) -> str:
    return decimal_text(value * 10**6, 3)


def _gb(value: Fraction) -> str:
    return decimal_text(gigabytes(value), 3)


def model_lines(config: CollectiveModelConfig) -> list[str]:
    """Return one line per placement and per message size, then the boundary."""

    lines = []
    for where in placements(config):
        crossings = " ".join(
            f"crossover_{tree}_bytes="
            + (
                decimal_text(point.message_bytes, 1)
                if point.message_bytes is not None
                else point.kind
            )
            for tree in ("tree", "double_tree")
            for point in (crossover(where.ranks, where.model, tree),)
        )
        lines.append(
            f"model system={where.system} nodes={where.nodes} ranks={where.ranks} "
            f"link={where.link} alpha_us={_us(where.model.alpha_seconds)} "
            f"beta_gb_per_second={_gb(1 / where.model.beta_seconds_per_byte)} "
            f"{crossings}"
        )
        for size in config.message_bytes:
            predictions = predict_message(where, size, config.element_bytes)
            cells = " ".join(
                f"{item.algorithm}_us={_us(item.seconds)} "
                f"{item.algorithm}_busbw={_gb(item.busbw)}"
                for item in predictions
            )
            lines.append(
                f"model system={where.system} nodes={where.nodes} bytes={size} "
                f"{cells} fastest={fastest(predictions).algorithm}"
            )
    lines.append(BOUNDARY_LINE)
    return lines


def summary_line(prefix: str, report: Mapping[str, object]) -> str:
    """Return the one line that names a verified report and its counts."""

    summary = report["summary"]
    cases = summary["simulated_cases"]
    return (
        f"{prefix}={report[DIGEST_FIELD]} config={report['config']['name']} "
        f"numpy_sum={summary['cases_matching_numpy_sum']}/{cases} "
        f"formulas={summary['cases_matching_formula']}/{cases} "
        f"placements={summary['placements']} "
        f"predictions={summary['predictions']} {BOUNDARY_LINE}"
    )


def _model(arguments: argparse.Namespace) -> list[str]:
    if arguments.output is not None:
        # Refuse a bad output before any work, then write only a verified report.
        _refuse_unusable_output(arguments.output, arguments.config)
    config = load_config(arguments.config)
    lines = model_lines(config)
    if arguments.output is not None:
        report = seal_report(build_report(config))
        verify_report(report, config=config)
        write_atomic(
            arguments.output,
            canonical_json_bytes(report) + b"\n",
            protected=(arguments.config,),
        )
        lines.append(summary_line("collective_report", report))
    return lines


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
            lines, passed = simulate_lines(arguments)
            lines.append(host_line(loads))
        elif arguments.command == "model":
            lines = _model(arguments)
        else:
            config = arguments.config
            plan = None if config is None else load_config(config)
            report = load_report(arguments.report, config=plan)
            lines = [summary_line("verified_collective", report)]
    except (CollectiveCheckError, CollectiveVerificationError) as error:
        # A simulated run of the build or a report failed its check.
        print(f"collective {arguments.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (OSError, TypeError, ValueError) as error:
        print(f"collective {arguments.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    for line in lines:
        print(line)
    return EXIT_OK if passed else EXIT_REJECTED


if __name__ == "__main__":
    raise SystemExit(main())
