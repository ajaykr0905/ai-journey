"""Simulate DDP gradient buckets, run the Day 84 CPU lab, verify its report.

``simulate`` prints the construction and rebuilt buckets of one check model
for each cap without torch, in the textbook ready order (reverse
registration); real DDP uses the observed order, which the run records.
``run`` prints the declared plan, checks the simulator against real DDP on
gloo ranks, runs the scaling sweep with its correctness check, verifies the
sealed report and publishes it atomically without writing over the config.
``verify`` rebuilds a report on the CPU, optionally against its config, and
never imports torch.

Exit codes: 0 success; 1 a report was read but failed verification; 2 usage
errors, unreadable or invalid inputs, refused outputs, and runs that failed
a check, a rank or the deadline; 3 this host cannot run the lab (no torch,
no torch.distributed or no gloo), so ``run`` stopped before it ran or wrote
anything. These are the codes of the earlier Day 73 to 82 labs.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from .ddp_bucket_config import MODES, load_config
from .ddp_bucket_io import load_report, save_report
from .ddp_bucket_models import MODEL_NAMES, parameter_specs
from .ddp_bucket_probe import UNMODELED_ENVIRONMENT
from .ddp_bucket_sim import DdpBucketError, simulate
from .ddp_bucket_verify import DdpBucketVerificationError
from .kernel_metal_cli import _refuse_unusable_output

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2
EXIT_UNAVAILABLE = 3
PROG = "ai-journey-ddp-bucket"
CLAIMS = "gpu=false cuda=false nccl=false multi_node=false production=false"


def build_parser() -> argparse.ArgumentParser:
    """Define ``simulate``, ``run`` and ``verify`` with no abbreviations."""

    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Simulate how DistributedDataParallel puts gradients into buckets, "
            "check it against real DDP and time DDP scaling with CPU processes "
            "and the gloo backend on this host; no GPU or NCCL is used."
        ),
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    simulate_command = commands.add_parser(
        "simulate",
        help="print simulated bucket layouts, without torch",
        allow_abbrev=False,
    )
    simulate_command.add_argument("--config", type=Path, required=True)
    simulate_command.add_argument("--model", choices=MODEL_NAMES, default="mlp")
    simulate_command.add_argument(
        "--bucket-cap-mb",
        help="one integer cap in MiB or 'default'; all check caps when omitted",
    )
    simulate_command.add_argument("--find-unused-parameters", action="store_true")
    run = commands.add_parser(
        "run", help="check and time real DDP on gloo CPU ranks", allow_abbrev=False
    )
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser(
        "verify", help="rebuild a sealed report on the CPU", allow_abbrev=False
    )
    verify.add_argument("--report", type=Path, required=True)
    verify.add_argument("--config", type=Path)
    return parser


def distributed_unavailable() -> str | None:
    """Why this host cannot run gloo ranks, or None when it can."""

    try:
        import torch.distributed as dist
    except ImportError:
        return "torch is not installed"
    if not dist.is_available():
        return "torch.distributed is not available"
    if not dist.is_gloo_available():
        return "the gloo backend is not available"
    return None


def _cap(value: int | None) -> str:
    return "default" if value is None else str(value)


def _caps(text: str | None, config) -> list[int | None]:
    if text is None:
        return list(config.check.bucket_caps_mb)
    if text == "default":
        return [None]
    if not text.isascii() or not text.isdecimal():
        raise DdpBucketError("--bucket-cap-mb must be an integer or 'default'")
    return [int(text)]


def simulate_lines(config, model: str, caps, search: bool) -> list[str]:
    """One header line and one line for each bucket of each layout."""

    specs = parameter_specs(model, config.model)
    lines = []
    for cap in caps:
        layout = simulate(specs, bucket_cap_mb=cap, find_unused_parameters=search)
        capacity = layout.capacity
        lines.append(
            f"simulate model={model} cap={_cap(cap)} "
            f"bucket_bytes_cap={capacity.bucket_bytes_cap} "
            f"first_bucket_bytes_cap={capacity.first_bucket_bytes_cap} "
            f"find_unused_parameters={str(search).lower()} "
            "ready_order=reverse_registration"
        )
        stages = [("construction", layout.construction)]
        if layout.rebuilt is not None:
            stages.append(("rebuilt", layout.rebuilt))
        for stage, buckets in stages:
            for bucket in buckets:
                lines.append(
                    f"simulate {stage} bucket={bucket.index} bytes={bucket.size_bytes} "
                    f"limit={bucket.size_limit} dtype={bucket.dtype} "
                    f"parameters={','.join(map(str, bucket.parameters))} "
                    f"first={specs[bucket.parameters[0]].name} "
                    f"last={specs[bucket.parameters[-1]].name}"
                )
    return lines


def plan_lines(config) -> list[str]:
    """The declared plan, printed before anything runs."""

    check, scaling, correctness = config.check, config.scaling, config.correctness
    return [
        f"plan config={config.sha256[:12]} name={config.name} seed={config.seed}",
        f"plan check world_size={check.world_size} models={','.join(MODEL_NAMES)} "
        f"caps={','.join(_cap(cap) for cap in check.bucket_caps_mb)} "
        f"find_unused_parameters=false,true iterations={check.iterations}",
        f"plan sweep world_sizes={','.join(map(str, scaling.world_sizes))} "
        f"modes={','.join(MODES)} "
        f"caps={','.join(map(str, scaling.bucket_caps_mb))} rounds={scaling.rounds} "
        f"warmup={scaling.warmup_steps} timed={scaling.timed_steps} "
        f"strong_global_batch={scaling.strong_global_batch} "
        f"weak_per_rank_batch={scaling.weak_per_rank_batch} "
        f"sequence_length={scaling.sequence_length} "
        f"allreduce_repeats={scaling.allreduce_repeats}",
        f"plan correctness world_sizes={','.join(map(str, correctness.world_sizes))} "
        f"steps={correctness.steps} global_batch={correctness.global_batch} "
        f"max_abs_error={correctness.max_abs_error:.1e}",
    ]


def _loads(values) -> str:
    return ",".join(f"{value:.2f}" for value in values)


def _ms(nanoseconds: float) -> str:
    return f"{nanoseconds / 1e6:.2f}"


def run_lines(report: dict[str, object]) -> list[str]:
    """What the run found: load, check, correctness, parts and efficiencies."""

    label = report["label"]
    check = report["check"]["summary"]
    scaling = report["scaling"]
    lines = [
        f"{label} load_average before={_loads(report['host_load']['before'])} "
        f"after={_loads(report['host_load']['after'])}",
        f"{label} check cases={check['cases']} exact={check['exact_cases']} "
        "ready_order_not_reverse_registration="
        f"{','.join(check['ready_order_not_reverse_registration']) or 'none'} "
        f"textbook_final_mismatches={check['textbook_final_mismatches']}",
    ]
    for record in scaling["correctness"]:
        lines.append(
            f"{label} correctness world_size={record['world_size']} "
            f"max_abs_error={record['max_abs_error']:.3e} "
            f"max_abs_update={record['max_abs_update']:.3e}"
        )
    for row in scaling["allreduce_full"]:
        lines.append(
            f"{label} allreduce_full world_size={row['world_size']} "
            f"bytes={row['gradient_bytes']} median_ms={_ms(row['median_ns'])} "
            f"iqr_ms={_ms(row['iqr_ns'])} gb_per_second={row['gb_per_second']:.3f}"
        )
    for point in scaling["points"]:
        lines.append(
            f"{label} point world_size={point['world_size']} mode={point['mode']} "
            f"cap={point['bucket_cap_mb']} buckets={point['bucket_count']} "
            f"step_ms={_ms(point['step']['median_ns'])} "
            f"step_iqr_ms={_ms(point['step']['iqr_ns'])} "
            f"compute_ms={_ms(point['compute']['median_ns'])} "
            f"local_backward_ms={_ms(point['local_backward']['median_ns'])} "
            f"exposed_ms={_ms(point['exposed_communication_ns'])} "
            f"allreduce_buckets_ms={_ms(point['allreduce_buckets']['median_ns'])} "
            f"hidden_ms={_ms(point['hidden_communication_ns'])}"
        )
    for row in scaling["efficiency"]:
        lines.append(
            f"{label} efficiency mode={row['mode']} cap={row['bucket_cap_mb']} "
            f"world_size={row['world_size']} efficiency={row['efficiency']:.3f} "
            f"compute_share={row['compute_share']:.3f} "
            f"communication_share={row['communication_share']:.3f}"
        )
    return lines


def summary_line(prefix: str, summary: dict[str, object]) -> str:
    """One line that names the report digest and its main numbers.

    A saved report holds its cap keys in sorted text order, so the caps are
    printed in numeric order and run and verify print the same line.
    """

    largest = summary["largest_world_size"]
    efficiencies = " ".join(
        f"efficiency_{mode}_{largest}_cap{cap}={value:.3f}"
        for mode, values in sorted(summary["efficiency_at_largest"].items())
        for cap, value in sorted(values.items(), key=lambda item: int(item[0]))
    )
    kind = "measurement" if summary["measured"] else "synthetic_load_averages"
    return (
        f"{prefix}_{kind}={summary['report_sha256']} "
        f"check_exact={summary['check_exact_cases']}/{summary['check_cases']} "
        f"correctness_max_abs_error={summary['correctness_max_abs_error']:.3e} "
        f"bound={summary['correctness_bound']:.1e} {efficiencies} "
        f"torch={summary['torch_version']} "
        f"load_before={_loads(summary['load_average_before'])} "
        f"load_after={_loads(summary['load_average_after'])} {CLAIMS}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
    unavailable: Callable[[], str | None] = distributed_unavailable,
) -> int:
    """Run one command and return its exit code; the keywords are for tests.

    An injected load reader makes the report synthetic, never a measurement.
    """

    args = build_parser().parse_args(argv)
    try:
        if args.command == "simulate":
            config = load_config(args.config)
            for line in simulate_lines(
                config,
                args.model,
                _caps(args.bucket_cap_mb, config),
                args.find_unused_parameters,
            ):
                print(line)
            return EXIT_OK
        if args.command == "verify":
            config = load_config(args.config) if args.config is not None else None
            _, summary = load_report(args.report, config=config)
            print(summary_line("verified_ddp_bucket", summary))
            return EXIT_OK
        reason = unavailable()
        if reason is not None:
            print(f"ddp-bucket run unavailable: {reason}", file=sys.stderr)
            return EXIT_UNAVAILABLE
        _refuse_unusable_output(args.output, args.config)
        if UNMODELED_ENVIRONMENT in os.environ:
            raise DdpBucketError(f"{UNMODELED_ENVIRONMENT} changes the rebuild order")
        config = load_config(args.config)
        for line in plan_lines(config):
            print(line, flush=True)
        from .ddp_bucket_report import measure_report

        report = measure_report(config, load_average=load_average or os.getloadavg)
        summary = save_report(
            args.output, report, config=config, protected=(args.config,)
        )
    except DdpBucketVerificationError as error:
        print(f"ddp-bucket {args.command} rejected: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"ddp-bucket {args.command} failed: {error}", file=sys.stderr)
        return EXIT_INVALID
    for line in run_lines(report):
        print(line)
    print(summary_line("ddp_bucket", summary))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
