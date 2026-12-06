"""Tabulate, prove, model and verify the Day 88 speculative decoding theory lab.

``tables`` prints E(k, alpha) for each alpha and draft length, the best k and
its gain for each alpha and draft cost ratio c, the break-even alpha, the
checks of Tables 1 and 4 of Leviathan et al. 2023, and the seeded draws of
Algorithm 1 against Equation (1).

``prove`` enumerates every draft outcome of each declared sampling case in
exact fractions and prints whether the output law equals the target and the
acceptance equals sum(min(p, q)).

``cost`` prints the cost model on the Day 61 plan and the declared Day 82
A100 and H100 inputs: the decode, draft and verify steps, the best k of each
alpha, and the batch sizes where speculation stops paying. It is a model on
declared inputs: no GPU, draft model or vLLM server ran.

With ``--output``, ``tables``, ``prove`` and ``cost`` build the same sealed
report of the whole config, verify it independently and write it
atomically, never over the config or a file that it references. ``verify``
recomputes a report on the CPU, optionally against the config that it must
come from and the files beside that config.

Exit codes: 0 success; 1 a check or a report failed; 2 usage errors,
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
from .spec_theory_acceptance import SpecTheoryCheckError, paper_mapping, tables_mapping
from .spec_theory_config import SpecTheoryConfig, load_config
from .spec_theory_cost import cost_mapping, load_inputs, read_references
from .spec_theory_report import DIGEST_FIELD, build_report, seal_report
from .spec_theory_sampling import PROOF_CHECKS, proofs_mapping
from .spec_theory_simulation import simulation_mapping
from .spec_theory_verify import (
    SpecTheoryVerificationError,
    load_report,
    verify_report,
)

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
PROG = "ai-journey-spec-theory"
BOUNDARY_LINE = (
    "boundary model=declared measured=false vllm=false gpu=false "
    "draft_model_run=false timed=false"
)


def build_parser() -> argparse.ArgumentParser:
    """Define the four commands, with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Compute the speculative decoding formulas of Leviathan et al. 2023 "
            "exactly, prove speculative sampling on small vocabularies, model the "
            "gain on declared A100 and H100 inputs, and verify the sealed report. "
            "Nothing runs vLLM, and nothing is timed."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("tables", "print the formula tables, the paper checks and the draws"),
        ("prove", "enumerate every sampling case in exact fractions"),
        ("cost", "print the declared GPU cost model"),
    ):
        command = commands.add_parser(
            name, help=f"{text}; --output also writes the report", allow_abbrev=False
        )
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output", type=Path)
    verify = commands.add_parser(
        "verify", help="recompute a sealed report on the CPU", allow_abbrev=False
    )
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--config", type=Path)
    return parser


def host_line(load_average: Callable[[], tuple[float, float, float]]) -> str:
    """Name the CPU host that ran the arithmetic, with its load averages."""

    loads = ",".join(f"{value:.2f}" for value in load_average())
    return (
        f"host machine={platform.machine()} python={platform.python_version()} "
        f"load_1m_5m_15m={loads} timed=false"
    )


def _value(mapping: Mapping[str, object]) -> Fraction:
    return Fraction(mapping["numerator"], mapping["denominator"])


def _dec(mapping: Mapping[str, object], places: int = 3) -> str:
    return decimal_text(_value(mapping), places)


def _flag(value: object) -> str:
    return "true" if value else "false"


def _exact(mapping: Mapping[str, object]) -> str:
    value = _value(mapping)
    return str(value.numerator) if value.denominator == 1 else str(value)


def table_lines(config: SpecTheoryConfig) -> tuple[list[str], bool]:
    """Return the formula tables, the paper checks and the draws, and the verdict."""

    grid = config.acceptance
    tables = tables_mapping(grid)
    lines = [
        f"tables config={config.name} alphas={len(grid.alphas)} "
        f"draft_costs={len(grid.draft_costs)} draft_tokens="
        + ",".join(str(k) for k in grid.draft_tokens)
    ]
    for row in tables["tokens"]:
        cells = " ".join(
            f"k{k}={_dec(value)}"
            for k, value in zip(grid.draft_tokens, row["tokens_per_step"])
        )
        lines.append(f"tokens alpha={_dec(row['alpha'], 2)} {cells}")
    for row in tables["gains"]:
        cells = " ".join(
            f"c{_dec(cell['draft_cost'], 2)}=k{cell['best_draft_tokens']}:"
            f"{_dec(cell['gain'])}"
            for cell in row["cells"]
        )
        lines.append(f"gain alpha={_dec(row['alpha'], 2)} {cells}")
    for row in tables["break_even"]:
        cells = " ".join(
            f"k{k}={_dec(value, 2)}"
            for k, value in zip(grid.break_even_draft_tokens, row["break_even_alpha"])
        )
        lines.append(f"break_even c={_dec(row['draft_cost'], 2)} {cells}")
    patterns = tables["patterns"]
    matched = sum(
        1
        for item in patterns
        if item["matches_capped_geometric"] and item["matches_equation_1"]
    )
    lines.append(
        f"patterns tables={len(patterns)} enumerated="
        f"{sum(item['patterns'] for item in patterns)} "
        f"equation_1={matched}/{len(patterns)}"
    )
    passed = matched == len(patterns)
    paper = paper_mapping({table.key: table for table in config.tables})
    first, fourth = paper["table_1"], paper["table_4"]
    for row in first["rows"]:
        ok = row["operations_within_rounding"] and row["speed_within_rounding"]
        passed = passed and ok
        lines.append(
            f"paper table=1 section={first['section']} alpha={row['alpha']} "
            f"gamma={row['gamma']} "
            f"operations={row['operations']}:{_dec(row['operations_model'], 4)} "
            f"speed={row['speed']}:{_dec(row['speed_model'], 4)} "
            f"within_rounding={_flag(ok)}"
        )
    for row in fourth["rows"]:
        passed = passed and row["range_within_rounding"]
        lines.append(
            f"paper table=4 section={fourth['section']} task={row['task']} "
            f"draft={row['draft']} "
            f"temperature={row['temperature']} gamma={row['gamma']} "
            f"alpha={row['alpha']} c={row['c']} expected={row['expected']} "
            f"model={_dec(row['expected_model'], 4)} "
            f"point_within_rounding={_flag(row['expected_within_rounding'])} "
            f"range={_dec(row['range_low'], 4)}-{_dec(row['range_high'], 4)} "
            f"range_within_rounding={_flag(row['range_within_rounding'])} "
            f"empirical={row['empirical']}"
        )
    simulation = simulation_mapping(config.simulation, grid)
    for cell in simulation["cells"]:
        ok = (
            cell["mean_within_bound"]
            and cell["acceptance_within_bound"]
            and cell["tokens_within_bound"]
        )
        passed = passed and ok
        lines.append(
            f"simulate alpha={_dec(cell['alpha'], 2)} k={cell['draft_tokens']} "
            f"steps={cell['steps']} mean_tokens={_dec(cell['mean_tokens'])} "
            f"equation_1={_dec(cell['expected_tokens'])} "
            f"z2={_dec(cell['mean_z_squared'], 2)} "
            f"acceptance={_dec(cell['acceptance'])} "
            f"acceptance_z2={_dec(cell['acceptance_z_squared'], 2)} "
            f"token_z2_max={_dec(cell['token_z_squared_max'], 2)} "
            f"within_z{simulation['z_bound']}={_flag(ok)}"
        )
    return lines, passed


def prove_lines(config: SpecTheoryConfig) -> tuple[list[str], bool]:
    """Return one line per case and per draft outcome, and whether all hold."""

    lines, passed = [], True
    for proof in proofs_mapping(config.cases):
        checks = " ".join(f"{name}={_flag(proof[name])}" for name in PROOF_CHECKS)
        passed = passed and all(proof[name] for name in PROOF_CHECKS)
        lines.append(
            f"prove case={proof['name']} vocabulary={proof['vocabulary']} "
            f"paths={proof['paths']} acceptance={_exact(proof['acceptance'])} "
            f"sum_min={_exact(proof['overlap'])} "
            f"lk_distance={_exact(proof['lk_distance'])} "
            f"residual_mass={_exact(proof['residual_mass'])} {checks}"
        )
        for draw in proof["draws"]:
            keep = draw["accept_probability"]
            rest = draw["residual"]
            lines.append(
                f"  token={draw['token']} p={_exact(draw['target'])} "
                f"q={_exact(draw['draft'])} "
                f"keep={'never-drawn' if keep is None else _exact(keep)} "
                f"kept={_exact(draw['accepted_mass'])} "
                f"rejected={_exact(draw['rejected_mass'])} "
                f"residual={'unused' if rest is None else _exact(rest)} "
                f"output={_exact(draw['output'])}"
            )
    return lines, passed


def _none(value: object) -> str:
    return "none" if value is None else str(value)


def cost_lines(config: SpecTheoryConfig, base: Path) -> list[str]:
    """Return one line per cost row and per summary entry, then the boundary."""

    _, references = load_inputs(config.cost, base)
    cost = cost_mapping(config.cost, references)
    lines = []
    for device in cost["inputs"]["devices"]:
        lines.append(
            f"device key={device['device']} math_path={device['math_path']} "
            f"declared_peak_tflops={_dec(device['peak_tflops'], 1)} "
            f"declared_gb_per_second={_dec(device['memory_gb_per_second'], 1)} "
            f"ridge_flops_per_byte={_dec(device['ridge_flops_per_byte'], 1)}"
        )
    for row in cost["rows"]:
        choices = " ".join(
            f"alpha{_dec(item['alpha'], 2)}=k{item['best_draft_tokens']}:"
            f"{_dec(item['gain'])}:{item['verdict']}"
            for item in row["choices"]
        )
        plan = row["plan_point"]
        lines.append(
            f"cost device={row['device']} context={row['context_tokens']} "
            f"batch={row['batch_size']} decode_ms={_dec(row['decode_ms'])} "
            f"decode_bound={row['decode_bound']} draft_ms={_dec(row['draft_ms'])} "
            f"c={_dec(row['draft_cost_ratio'])} fits={_flag(row['baseline_fits'])} "
            f"{choices} plan_k{plan['best_draft_tokens']}="
            f"{_dec(plan['gain'])}:{plan['verdict']}"
        )
    for item in cost["summary"]:
        lines.append(
            f"stops device={item['device']} context={item['context_tokens']} "
            f"alpha={_dec(item['alpha'], 2)} "
            f"largest_paying_batch={_none(item['largest_paying_batch'])} "
            f"first_batch_where_it_stops={_none(item['first_batch_where_it_stops'])} "
            f"first_compute_bound_decode="
            f"{_none(item['first_compute_bound_decode_batch'])} "
            f"first_batch_that_does_not_fit="
            f"{_none(item['first_batch_that_does_not_fit'])}"
        )
    lines.append(BOUNDARY_LINE)
    return lines


def summary_line(prefix: str, report: Mapping[str, object]) -> str:
    """Return the one line that names a verified report and its counts."""

    summary = report["summary"]
    return (
        f"{prefix}={report[DIGEST_FIELD]} config={report['config']['name']} "
        f"gain_cells={summary['gain_cells']} "
        f"table_4_point={summary['table_4_rows_within_rounding_at_printed_inputs']}/"
        f"{summary['table_4_rows']} "
        f"table_4_range={summary['table_4_rows_within_rounding_range']}/"
        f"{summary['table_4_rows']} "
        f"simulation_cells={summary['simulation_cells']} "
        f"sampling_cases={summary['sampling_cases']} "
        f"cost_rows={summary['cost_rows']} {BOUNDARY_LINE}"
    )


def _references(config: SpecTheoryConfig, base: Path) -> tuple[Path, ...]:
    return tuple(base / item.file for item in config.cost.references)


def _write_report(path: Path, output: Path) -> str:
    """Build, verify and write the sealed report; return its summary line."""

    config = load_config(path)
    protected = (path, *_references(config, path.parent))
    for item in protected:
        _refuse_unusable_output(output, item)
    references = read_references(config.cost, path.parent)
    report = seal_report(build_report(config, references))
    verify_report(report, config=config, references=references)
    write_atomic(output, canonical_json_bytes(report) + b"\n", protected=protected)
    return summary_line("spec_theory_report", report)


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
        if arguments.command == "verify":
            config = references = None
            if arguments.config is not None:
                config = load_config(arguments.config)
                _, references = load_inputs(config.cost, arguments.config.parent)
            report = load_report(arguments.report, config=config, references=references)
            lines = [summary_line("verified_spec_theory", report)]
        else:
            config = load_config(arguments.config)
            if arguments.command == "tables":
                lines, passed = table_lines(config)
            elif arguments.command == "prove":
                lines, passed = prove_lines(config)
            else:
                lines = cost_lines(config, arguments.config.parent)
            lines.append(host_line(loads))
            if arguments.output is not None and passed:
                lines.append(_write_report(arguments.config, arguments.output))
    except (SpecTheoryCheckError, SpecTheoryVerificationError) as error:
        # A check of the build or a report failed.
        print(f"spec theory {arguments.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (OSError, TypeError, ValueError) as error:
        print(f"spec theory {arguments.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    for line in lines:
        print(line)
    return EXIT_OK if passed else EXIT_REJECTED


if __name__ == "__main__":
    raise SystemExit(main())
