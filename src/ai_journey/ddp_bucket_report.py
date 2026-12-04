"""Seal one Day 84 report: the real-DDP bucket check, the sweep and correctness.

A run reads the load averages, runs the layout check on gloo ranks, runs the
scaling sweep (whose round 0 launches also check correctness), reads the
load averages again and seals everything with the SHA-256 scheme of
``memory_access_report``. The seal detects drift and tampering. It is not a
signature and cannot prove that a timing was observed.

The report keeps every raw reading: each check case as the ranks saw it and
each sample of each rank. The derived sections are rebuilt from them by the
same pure functions that the verifier calls. Only a run that used the host's
``os.getloadavg`` is a measurement; an injected load reader makes the whole
report synthetic, because its load averages then describe nothing real.
"""

from __future__ import annotations

import os
import platform
import re
from collections.abc import Callable

from .ddp_bucket_analysis import derive_scaling, load_triple
from .ddp_bucket_check import check_sweep_layouts, compare_cases
from .ddp_bucket_config import DdpBucketConfig
from .ddp_bucket_sim import (
    DEFAULT_BUCKET_CAP_MB,
    DEFAULT_FIRST_BUCKET_BYTES,
    MODELED_TORCH,
    SOURCES,
    UNMODELED,
    DdpBucketError,
)
from .memory_access_benchmark import PERCENTILE_METHOD, TIMER
from .memory_access_report import DIGEST_FIELD, seal_report

REPORT_SCHEMA_VERSION = 1
REPORT_KIND = "ddp_gradient_bucketing"
MEASUREMENT_LABEL = "cpu_gloo_measurement"
SYNTHETIC_LABEL = "synthetic_load_averages"
REPORT_DIGEST_FIELD = DIGEST_FIELD
LOAD_AVERAGE_SOURCE = (
    "os.getloadavg(): the 1, 5 and 15 minute load averages that uptime prints, "
    "read before the layout check, after the last launch and around each launch"
)
STEP_RULE = (
    "each step is the largest duration over ranks; a point pools the timed steps "
    "of every round; step = forward + backward + update of a DDP step; compute = "
    "local forward + local backward under no_sync + the same update; exposed "
    "communication = median step - median compute"
)
_FALSE_CLAIMS = {
    "gpu_used": False,
    "cuda_used": False,
    "nccl_used": False,
    "multi_node": False,
    "fsdp_used": False,
    "rpc_used": False,
    "production_claim": False,
    "portable_performance_claim": False,
}
MEASUREMENT_BOUNDARY = {
    "cpu_processes_gloo_one_host": True,
    "host_specific": True,
    **_FALSE_CLAIMS,
    "statement": (
        "These are wall-clock timings of CPU processes on the one host that made "
        "this report, with the gloo backend over loopback, at the recorded load "
        "averages. Each rank ran one torch thread, and all ranks shared the "
        "host's cores with each other and with other jobs, so the numbers hold "
        "that contention. No GPU, CUDA, NCCL, NVLink, InfiniBand or second host "
        "was used. The numbers do not measure or predict GPU, NCCL, multi-node "
        "or production DDP performance. The bucket layouts are the layouts that "
        "real DDP built on this host; the simulator restates the torch 2.15.0 "
        "rules and matched every one of them."
    ),
}
SYNTHETIC_BOUNDARY = {
    "cpu_processes_gloo_one_host": False,
    "synthetic_load_averages": True,
    **_FALSE_CLAIMS,
    "statement": (
        "An injected load-average reader made this report, so its load averages "
        "describe no host and the report is not a measurement of this host or "
        "of any other host. No GPU, CUDA, NCCL or second host was used."
    ),
}
RECOMPUTED = (
    "the config, its digest and the plan order of every launch and point",
    "every simulator prediction and every check comparison, from the recorded "
    "parameter lists and ready orders",
    "the analytic parameter list of each check model and of the sweep model",
    "every step, compute, part, spread and all-reduce summary, every exposed and "
    "hidden communication time, rate, efficiency and share, from the raw samples",
    "the correctness agreement of the ranks and the declared bound",
    "the summary and the SHA-256 seal",
)
NOT_RECOMPUTED = (
    "the raw samples of every rank: checked for form, count and sign only",
    "the bucket layouts, ready orders and logger fields that torch reported: "
    "checked against the simulator, not observed again",
    "the correctness errors, update sizes and fingerprints: checked for "
    "agreement and against the bound, not recomputed",
    "the load averages, the torch version and the host environment: checked for "
    "form only",
)
_TOKEN = re.compile(r"[A-Za-z0-9_.+\-]{1,40}")


def _token(value: object) -> str:
    if isinstance(value, str) and _TOKEN.fullmatch(value) is not None:
        return value
    return "unknown"


def host_environment(torch_version: object) -> dict[str, object]:
    """Interpreter, torch and platform tokens; never a host or user name."""

    return {
        "python_version": _token(platform.python_version()),
        "python_implementation": _token(platform.python_implementation()),
        "torch_version": _token(torch_version),
        "platform_system": _token(platform.system()),
        "platform_machine": _token(platform.machine()),
        "logical_cpus": os.cpu_count() or 0,
        "torch_threads_per_rank": 1,
        "backend": "gloo",
        "device": "cpu",
    }


def report_summary(report: dict[str, object]) -> dict[str, object]:
    """The numbers that the CLI prints, read from a built report."""

    check = report["check"]["summary"]
    scaling = report["scaling"]
    correctness = scaling["correctness"]
    return {
        "measured": report["measured"],
        "label": report["label"],
        "config_sha256": report["config_sha256"],
        "torch_version": report["environment"]["torch_version"],
        "check_cases": check["cases"],
        "check_exact_cases": check["exact_cases"],
        "ready_order_not_reverse_registration": check[
            "ready_order_not_reverse_registration"
        ],
        "textbook_final_mismatches": check["textbook_final_mismatches"],
        "correctness_world_sizes": [record["world_size"] for record in correctness],
        "correctness_max_abs_error": max(
            record["max_abs_error"] for record in correctness
        ),
        "correctness_bound": report["config"]["correctness"]["max_abs_error"],
        "efficiency_at_largest": scaling["summary"]["efficiency_at_largest"],
        "largest_world_size": scaling["summary"]["largest_world_size"],
        "load_average_before": report["host_load"]["before"],
        "load_average_after": report["host_load"]["after"],
    }


def build_report(
    config: DdpBucketConfig,
    check: dict[str, object],
    launches: list[dict[str, object]],
    *,
    load_before: list[float],
    load_after: list[float],
    environment: dict[str, object],
    measured: bool,
) -> dict[str, object]:
    """Compare, derive and seal; raise ``DdpBucketError`` on any plan breach."""

    if type(measured) is not bool:
        raise DdpBucketError("measured must be a boolean")
    if type(check) is not dict or set(check) != {
        "world_size",
        "torch_version",
        "cases",
    }:
        raise DdpBucketError("check fields do not match")
    if check["world_size"] != config.check.world_size:
        raise DdpBucketError("the check ran with another world size")
    comparisons, summary = compare_cases(check["cases"], config)
    scaling = derive_scaling(config, launches)
    check_sweep_layouts(config, check["cases"], launches)
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "label": MEASUREMENT_LABEL if measured else SYNTHETIC_LABEL,
        "measured": measured,
        "config": config.to_mapping(),
        "config_sha256": config.sha256,
        "environment": environment,
        "host_load": {
            "source": LOAD_AVERAGE_SOURCE,
            "before": load_triple(load_before, "load before"),
            "after": load_triple(load_after, "load after"),
        },
        "timer": TIMER,
        "percentile_method": PERCENTILE_METHOD,
        "step_rule": STEP_RULE,
        "simulator": {
            "modeled_torch": MODELED_TORCH,
            "default_bucket_cap_mb": DEFAULT_BUCKET_CAP_MB,
            "default_first_bucket_bytes": DEFAULT_FIRST_BUCKET_BYTES,
            "sources": list(SOURCES),
            "unmodeled": list(UNMODELED),
        },
        "check": {
            **check,
            "comparisons": comparisons,
            "summary": summary,
        },
        "scaling": {"launches": launches, **scaling},
        "boundary": MEASUREMENT_BOUNDARY if measured else SYNTHETIC_BOUNDARY,
        "recomputed": list(RECOMPUTED),
        "not_recomputed": list(NOT_RECOMPUTED),
    }
    report["summary"] = report_summary(report)
    return seal_report(report)


def measure_report(
    config: DdpBucketConfig,
    *,
    load_average: Callable[[], tuple[float, float, float]] = os.getloadavg,
) -> dict[str, object]:
    """Run the check and the sweep on real gloo ranks, then seal the report."""

    from .ddp_bucket_probe import run_layout_check
    from .ddp_bucket_worker import run_scaling

    before = list(load_average())
    check = run_layout_check(config)
    launches = run_scaling(config, load_average=load_average)
    after = list(load_average())
    return build_report(
        config,
        check,
        launches,
        load_before=before,
        load_after=after,
        environment=host_environment(check["torch_version"]),
        measured=load_average is os.getloadavg,
    )
