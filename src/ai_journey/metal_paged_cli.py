"""Run and verify the Day 86 paged-attention decode lab on this host's Apple GPU.

``run`` loads a config and a gpu-ceilings report, which the Day 74 verifier
must accept, prints the declared plan, compiles the library through
``torch.mps.compile_shader``, measures the exp probe, checks P1 at each
block size and C1 on the correctness cases, times the five sides on the
MPS device in one rotated run per point, measures the KV memory of each
side for the seeded mix, verifies the sealed report and publishes it
atomically without ever writing over its inputs. A backend or clock
injected through ``main`` yields a report printed and verified as synthetic
timing. ``verify`` recomputes a report on the CPU, optionally against the
config and the gpu-ceilings report that it must come from, and never
imports torch.

Exit codes: 0 success; 1 a report was read but failed verification; 2 usage
errors, unreadable or invalid inputs, refused outputs, and runs that failed
a check, hit a device error or exceeded their budget; 3 this host cannot run
Metal kernels through PyTorch (not macOS, no torch, no MPS device or no
``torch.mps.compile_shader``), so ``run`` stopped before it measured or
wrote anything. These are the codes of the Day 73 to 82 Metal labs.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from .kernel_metal_cli import _refuse_unusable_output
from .memory_access_report_io import paths_alias
from .metal_paged_config import load_config
from .metal_paged_io import load_report, read_ceiling, save_report
from .metal_paged_report import measure_report
from .metal_paged_runtime import MetalPagedUnavailableError
from .metal_paged_source import MetalPagedError
from .metal_paged_verify import MetalPagedVerificationError

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
PROG = "ai-journey-metal-paged"
CLAIMS = "cuda=false nvidia=false vllm=false serving=false"
_MIB = 1 << 20


def build_parser() -> argparse.ArgumentParser:
    """Define the ``run`` and ``verify`` commands with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Check, time and measure paged and contiguous float32 decode attention "
            "kernels against torch.nn.functional.scaled_dot_product_attention on "
            "this host's Apple GPU, with a measured bandwidth ceiling; no CUDA "
            "kernel, NVIDIA GPU or vLLM is used."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run",
        help="check, time and measure every Day 86 side on this Apple GPU",
        allow_abbrev=False,
    )
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--ceilings", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser(
        "verify",
        help="recompute a sealed report on the CPU, without torch",
        allow_abbrev=False,
    )
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--config", type=Path)
    verify.add_argument("--ceilings", type=Path)
    return parser


def _label(report: dict[str, object]) -> str:
    return "apple_gpu_metal_measurement" if report["measured"] else "synthetic_timing"


def _loads(values: list[float]) -> str:
    return ",".join(f"{value:.2f}" for value in values)


def _flag(value: bool | None) -> str:
    return "none" if value is None else "true" if value else "false"


def plan_lines(label: str, plan: dict[str, object]) -> list[str]:
    """Print the plan that a report sealed: one line for each step."""

    return [
        f"{label} plan step={step['step']} first={step['first']} "
        f"base={step['base']} batches={'|'.join(map(str, step['batches']))} "
        f"predicted={'|'.join(step['predicted'])}"
        for step in plan["steps"]
    ]


def _run_lines(report: dict[str, object]) -> list[str]:
    label = _label(report)
    load = report["host_load"]
    ceiling = report["ceiling"]
    probe = report["exp_probe"]
    lines = [
        f"{label} load_average before={_loads(load['before'])} "
        f"after={_loads(load['after'])}",
        f"{label} ceiling gb_per_second={ceiling['gb_per_second']:.2f} "
        f"report={ceiling['report_sha256'][:12]} "
        f"measured={_flag(ceiling['measured'])} "
        f"load_before={_loads(ceiling['load_average_before'])}",
        f"{label} probe function=exp max_ulps={probe['max_ulps']:.3f} "
        f"holds={_flag(probe['holds'])}",
    ]
    for case in report["correctness"]["cases"]:
        layout = case["layout"]
        sentinels = sum(
            entry["sentinel_rows"]
            for entry in (*case["placements"].values(), case["contiguous"])
        )
        lines.append(
            f"{label} correctness case={case['index']} "
            f"sequences={layout['sequences']} shortest={layout['shortest']} "
            f"longest={layout['longest']} head_dim={layout['head_dim']} "
            f"inputs={case['case']['inputs']} "
            f"free_blocks={case['case']['free_blocks']} sentinel_rows={sentinels} "
            + " ".join(
                f"{name}_bound_ratio={entry['max_bound_ratio']:.2e} "
                f"{name}_identical={_flag(entry['identical_repeats'])}"
                for name, entry in case["outputs"].items()
            )
            + f" unscaled_exp_overflows={_flag(case['unscaled_exp_overflows'])}"
        )
    for point, row in zip(report["benchmark"]["points"], report["speedup"]["points"]):
        sides = " ".join(
            f"{name}_us={entry['median_ns_per_call'] / 1e3:.1f} "
            f"{name}_iqr_us={entry['iqr_ns_per_call'] / 1e3:.1f} "
            f"{name}_gbps={entry['effective_gb_per_second']:.1f} "
            f"{name}_of_ceiling={entry['effective_fraction_of_bandwidth']:.3f}"
            for name, entry in row["rates"].items()
        )
        calls = point["sides"]["c1"]["calls_per_sample"]
        lines.append(
            f"{label} benchmark point={point['index']} batch={point['batch']} "
            f"context={point['context']} head_dim={point['head_dim']} "
            f"calls_per_sample={calls} {sides}"
        )
        lines.append(
            f"{label} verdicts point={row['index']} batch={row['batch']} "
            f"context={row['context']} head_dim={row['head_dim']} "
            + " ".join(
                f"{step['step']}={step['ratio']:.3f}:{step['verdict']}:"
                f"{'held' if step['held'] else 'missed'}"
                for step in row["steps"]
            )
        )
    mix = report["memory"]["mix"]
    lines.append(
        f"{label} memory sequences={mix['layout']['sequences']} "
        f"tokens={mix['tokens']['tokens']} longest={mix['layout']['longest']} "
        + " ".join(
            f"{name}_kv_mib={entry['construction_bytes']['kv'] / _MIB:.1f} "
            f"{name}_allocated_mib={entry['allocated_current_bytes'] / _MIB:.1f} "
            f"{name}_peak_driver_mib="
            f"{entry['peak_driver_over_before_bytes'] / _MIB:.1f}"
            for name, entry in mix["sides"].items()
        )
    )
    captured = report["warnings"]
    lines.append(
        f"{label} warnings count={captured['count']} distinct={captured['distinct']} "
        "torch_imported_before_capture="
        f"{_flag(captured['torch_imported_before_capture'])}"
    )
    return lines


def _summary_line(prefix: str, summary: dict[str, object]) -> str:
    held = sum(record["held"] for record in summary["hypotheses"].values())
    judged = sum(
        record["held"] + record["missed"] for record in summary["hypotheses"].values()
    )
    counts = (
        f"correctness_cases={summary['correctness_cases']} "
        f"benchmark_points={summary['benchmark_points']} "
        f"max_bound_ratio={max(summary['max_bound_ratio'].values()):.3e} "
        f"sentinel_rows={summary['sentinel_rows']} "
        f"hypotheses_held={held}/{judged} "
        f"plan={summary['plan_sha256'][:12]} "
        f"bandwidth={summary['bandwidth_gb_per_second']:.2f} "
        f"scope={summary['scope']} "
        f"load_before={_loads(summary['load_average_before'])} "
        f"load_after={_loads(summary['load_average_after'])}"
    )
    if summary["measured"]:
        return f"{prefix}_measurement={summary['report_sha256']} {counts} {CLAIMS}"
    return (
        f"{prefix}_synthetic_timing={summary['report_sha256']} {counts} "
        f"measured=false {CLAIMS}"
    )


def _refuse_inputs(output: Path, config: Path, ceilings: Path) -> None:
    _refuse_unusable_output(output, config)
    if paths_alias(output, ceilings):
        raise MetalPagedError("report output must not alias the ceiling report")


def main(
    argv: Sequence[str] | None = None,
    *,
    backend: object | None = None,
    clock: Callable[[], int] | None = None,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
) -> int:
    """Run one command and return its exit code; the keywords are for tests.

    A replaced backend or clock makes the report synthetic, never a
    measurement.
    """

    args = build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            config = load_config(args.config) if args.config is not None else None
            ceiling = read_ceiling(args.ceilings) if args.ceilings is not None else None
            _, summary = load_report(args.report, config=config, ceiling=ceiling)
            print(_summary_line("verified_metal_paged", summary))
            return EXIT_OK
        _refuse_inputs(args.output, args.config, args.ceilings)
        config = load_config(args.config)
        ceiling = read_ceiling(args.ceilings)
        report = measure_report(
            config,
            ceiling,
            backend=backend,
            clock=clock or time.perf_counter_ns,
            load_average=load_average or os.getloadavg,
        )
        summary = save_report(
            args.output,
            report,
            config=config,
            ceiling=ceiling,
            protected=(args.config, args.ceilings),
        )
    except MetalPagedUnavailableError as error:
        print(f"metal-paged {args.command} unavailable: {error}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except MetalPagedVerificationError as error:
        print(f"metal-paged {args.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"metal-paged {args.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    for line in plan_lines(_label(report), report["plan"]):
        print(line)
    for line in _run_lines(report):
        print(line)
    print(_summary_line("metal_paged", summary))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
