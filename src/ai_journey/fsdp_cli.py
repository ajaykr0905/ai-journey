"""Model, check and verify the Day 84 FSDP sharding lab from one command line.

``model`` prints the per-rank model-state bytes of DDP and ZeRO stages 1 to
3 for the declared sizes and world sizes, the ring volume of one step, the
simulated sharding of the toy model and the where-each-fits decisions. It
is a model of model states, not a measurement. With ``--output`` it also
writes the sealed model report. It needs no torch run.

``shard`` runs torch FSDP1 and FSDP2 on the toy model in owned CPU worker
processes with gloo at each declared world size, compares every rank with
the simulation and writes a sealed report. It measures no time and no
memory. When this host cannot run torch FSDP on CPU with gloo, ``shard``
stops with exit code 3 before it writes a byte. A runner injected through
``main`` gives a synthetic report.

``verify`` recomputes a sealed report from the config on the CPU. It needs
no torch.

Exit codes: 0 success; 1 the verifier rejected a report, the paper check
failed or a rank did not match the simulation (``model`` and ``shard`` still
write a report whose paper check failed or whose ranks did not all match, so
the cause can be read, but never one that the verifier rejects); 2 usage
errors, unreadable or invalid inputs, refused outputs and failed workers; 3
this host cannot run torch FSDP on CPU with gloo, so ``shard`` wrote
nothing. These are the codes of the Day 73 to 82 labs.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .fsdp_config import STRATEGIES, FsdpConfig, FsdpLabError, load_config
from .fsdp_memory import gigabyte_text
from .fsdp_probe import FsdpTorchUnavailableError, TorchRunner, torch_unavailable_reason
from .fsdp_report import DIGEST_FIELD, build_report, seal_report
from .fsdp_verify import (
    MAX_REPORT_BYTES,
    FsdpVerificationError,
    load_report,
    verify_report,
)
from .kernel_launch_io import canonical_json_bytes, write_atomic
from .kernel_metal_cli import _refuse_unusable_output

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
PROG = "python -m ai_journey.fsdp_cli"
NAME = "fsdp"
KINDS = {
    "declared_model": "model",
    "torch_cpu_gloo_check": "check",
    "synthetic_check": "synthetic",
}
_SHORT = {"ddp": "ddp", "zero-1": "zero1", "zero-2": "zero2", "zero-3": "zero3"}


def build_parser() -> argparse.ArgumentParser:
    """Define the three commands, each with explicit paths and no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Model per-rank model-state memory and ring volume of DDP and ZeRO "
            "stages 1 to 3, check FSDP sharding against torch on CPU with gloo, "
            "and verify the sealed report. Nothing runs on a GPU."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    model = commands.add_parser(
        "model",
        help="print the models of the declared inputs; not a measurement",
        allow_abbrev=False,
    )
    model.add_argument("--config", type=Path, required=True)
    model.add_argument("--output", type=Path)
    shard = commands.add_parser(
        "shard",
        help="shard the toy model with torch FSDP on CPU and gloo; compare",
        allow_abbrev=False,
    )
    shard.add_argument("--config", type=Path, required=True)
    shard.add_argument("--output", type=Path, required=True)
    shard.add_argument("--timeout-seconds", type=int, default=300)
    verify = commands.add_parser(
        "verify",
        help="recompute a sealed report on the CPU",
        allow_abbrev=False,
    )
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--config", type=Path, required=True)
    return parser


def _rows(section: Mapping, size: str, world: int) -> dict[str, Mapping]:
    return {
        row["strategy"]: row
        for row in section["rows"]
        if row["label"] == size and row["world_size"] == world
    }


def model_lines(report: Mapping[str, object], config: FsdpConfig) -> list[str]:
    """Return the memory, volume, sharding and fit lines of a report."""

    memory, communication = report["memory"], report["communication"]
    lines = [
        f"fsdp_model config_sha256={report['config_sha256']} "
        f"sizes={','.join(size.label for size in config.model_sizes)} "
        f"worlds={','.join(str(world) for world in config.world_sizes)} "
        "bytes_per_parameter="
        + ",".join(
            f"{family}:{width}"
            for family, width in memory["bytes_per_parameter"].items()
        )
    ]
    for size in config.model_sizes:
        for world in config.world_sizes:
            states = _rows(memory, size.label, world)
            lines.append(
                f"fsdp_memory size={size.label} world={world} "
                + " ".join(
                    f"{_SHORT[key]}_gb={gigabyte_text(config, states[key]['padded_bytes'])}"
                    for key in STRATEGIES
                )
                + f" zero3_padding={states['zero-3']['padding_elements']}"
            )
    check = memory["paper_check"]
    forms = check["forms"]
    count = len(check["figure_1"]) + len(check["table_1"])
    within = sum(
        item["within_one_unit"] for item in check["figure_1"] + check["table_1"]
    )
    lines.append(
        f"fsdp_paper_check values={count} within_one_unit={within} "
        + " ".join(f"{form}={total}" for form, total in forms.items())
    )
    for size in config.model_sizes:
        for world in config.world_sizes:
            volume = _rows(communication, size.label, world)
            lines.append(
                f"fsdp_comm size={size.label} world={world} "
                + " ".join(
                    f"{_SHORT[key]}_gb={gigabyte_text(config, volume[key]['padded_bytes'])}"
                    for key in STRATEGIES
                )
                + f" zero3_over_ddp={communication['strategies'][3]['ratio_to_ddp']['decimal']}"
            )
    for item in report["sharding"]["cases"]:
        lines.append(
            f"fsdp_shard case={item['case']} world={item['world_size']} "
            f"padding={item['padding']} held_per_rank="
            + "/".join(
                ",".join(str(value) for value in unit["held_per_rank"])
                for unit in item["units"]
            )
        )
    for row in report["fit"]["decisions"]:
        lines.append(
            f"fsdp_fit size={row['label']} decision={row['decision']} "
            f"replica_gb={gigabyte_text(config, row['replica_bytes'])} "
            f"device_gb={gigabyte_text(config, row['device_memory_bytes'])} "
            "smallest_world="
            + ",".join(
                f"{key}:{value if value is not None else 'none'}"
                for key, value in row["smallest_world_size"].items()
            )
        )
    return lines


def check_lines(report: Mapping[str, object]) -> list[str]:
    """Return one line for each world size of the check and its summary."""

    section = report["torch_check"]
    lines = []
    for world in section["world_sizes"]:
        rows = [row for row in section["comparisons"] if row["world_size"] == world]
        lines.append(
            f"fsdp_check world={world} comparisons={len(rows)} "
            f"layout_matches={sum(row['layout_matches'] for row in rows)} "
            f"loss_matches={sum(row['loss_matches_local'] for row in rows)} "
            f"grad_layout_matches={sum(row['grad_layout_matches'] for row in rows)}"
        )
    summary = section["summary"]
    lines.append(
        f"fsdp_check_summary runner={section['runner']} "
        f"torch={section['torch_version']} backend={section['backend']} "
        f"all_match={str(summary['all_match']).lower()}"
    )
    return lines


def summary_line(prefix: str, report: Mapping[str, object]) -> str:
    """Return the one line that names a sealed report and its host load."""

    load = report["host_load"]
    return (
        f"{prefix}_{KINDS[report['label']]}={report[DIGEST_FIELD]} "
        f"label={report['label']} "
        f"load_before={','.join(f'{v:.2f}' for v in load['before'])} "
        f"load_after={','.join(f'{v:.2f}' for v in load['after'])} "
        "gpu=false nccl=false memory_measured=false time_measured=false"
    )


def _problems(report: Mapping[str, object]) -> list[str]:
    problems = []
    if not report["memory"]["paper_check"]["all_within_one_unit"]:
        problems.append("the memory model misses a paper value by a printed unit")
    check = report["torch_check"]
    if check is not None and not check["summary"]["all_match"]:
        summary = check["summary"]
        problems.append(
            f"{summary['layout_matches']} of {summary['comparisons']} rank records "
            "match the simulated layout"
        )
    return problems


def _write(output: Path, report: Mapping[str, object], config: Path) -> None:
    """Write a report only when ``verify`` can read the file back."""

    payload = canonical_json_bytes(report) + b"\n"
    if len(payload) > MAX_REPORT_BYTES:
        raise FsdpLabError(
            f"report exceeds {MAX_REPORT_BYTES} bytes, the most that verify reads"
        )
    write_atomic(output, payload, protected=(config,))


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Callable[[Path, int], list] | None = None,
    clock: Callable[[], float] | None = None,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
) -> int:
    """Run one command and return its exit code; the keywords are for tests.

    A replaced runner makes a check report synthetic. The torch runner
    refuses a replaced clock or load average.
    """

    arguments = build_parser().parse_args(argv)
    clock = clock or time.time
    load_average = load_average or os.getloadavg
    try:
        if arguments.command == "model":
            if arguments.output is not None:
                _refuse_unusable_output(arguments.output, arguments.config)
            config = load_config(arguments.config)
            report = seal_report(
                build_report(arguments.config, clock=clock, load_average=load_average)
            )
            verify_report(report, arguments.config)
            if arguments.output is not None:
                _write(arguments.output, report, arguments.config)
            lines = [*model_lines(report, config), summary_line("fsdp", report)]
        elif arguments.command == "shard":
            _refuse_unusable_output(arguments.output, arguments.config)
            load_config(arguments.config)
            if runner is None:
                reason = torch_unavailable_reason()
                if reason is not None:
                    raise FsdpTorchUnavailableError(reason)
                chosen = TorchRunner(timeout_seconds=arguments.timeout_seconds)
            else:
                chosen = runner
            report = seal_report(
                build_report(
                    arguments.config,
                    clock=clock,
                    load_average=load_average,
                    runner=chosen,
                )
            )
            verify_report(report, arguments.config)
            _write(arguments.output, report, arguments.config)
            lines = [*check_lines(report), summary_line("fsdp", report)]
        else:
            report = load_report(arguments.report, arguments.config)
            lines = [summary_line("verified_fsdp", report)]
    except FsdpTorchUnavailableError as error:
        print(f"{NAME} {arguments.command} unavailable: {error}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except FsdpVerificationError as error:
        print(f"{NAME} {arguments.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (OSError, TypeError, ValueError, RuntimeError, KeyError) as error:
        print(f"{NAME} {arguments.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    for line in lines:
        print(line)
    problems = _problems(report)
    for problem in problems:
        print(f"{NAME} {arguments.command} rejected: {problem}", file=sys.stderr)
    return EXIT_REJECTED if problems else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
