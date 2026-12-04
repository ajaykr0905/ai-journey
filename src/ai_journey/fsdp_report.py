"""Sealed report of the Day 84 FSDP lab: models, simulation, table and check.

``build_report`` always holds the declared config, the memory model, the
communication model, the simulated sharding of every case and the
where-each-fits table. With a runner, it also runs the sharding check at
each declared world size and keeps every rank receipt and its comparison.
``seal_report`` adds a SHA-256 over the canonical JSON of all other fields.
The seal detects drift. It is not a signature.

The label says where the check section came from. ``declared_model``: no
check, only models of declared inputs. ``torch_cpu_gloo_check``:
``TorchRunner`` ran torch FSDP on CPU with gloo on this host, so the report
takes only the host clock and load averages. Any other runner gives
``synthetic_check``. No label claims a GPU, NCCL or multi-node run, and no
label claims a measured memory size or time.
"""

from __future__ import annotations

import math
import os
import platform
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from .fsdp_comm import communication_section
from .fsdp_config import FsdpConfig, FsdpLabError, config_sha256, read_config
from .fsdp_fit import fit_section
from .fsdp_memory import memory_section
from .fsdp_probe import FsdpProbeError, TorchRunner, compare_receipts
from .fsdp_shard import sharding_section
from .kernel_launch_io import canonical_sha256

SCHEMA_VERSION = 1
REPORT_KIND = "fsdp_sharding_lab"
DIGEST_FIELD = "report_sha256"
MODEL_LABEL = "declared_model"
TORCH_LABEL = "torch_cpu_gloo_check"
SYNTHETIC_LABEL = "synthetic_check"
LABELS = (MODEL_LABEL, TORCH_LABEL, SYNTHETIC_LABEL)
TORCH_RUNNER = "torch_runner"
INJECTED_RUNNER = "injected_runner"
_MODEL_STATEMENT = (
    "The report holds models of declared inputs: model-state bytes and ring "
    "volume per rank, a simulation of FSDP sharding and a table of declared "
    "rules. It covers model states only, not activations or fragmentation. "
    "No GPU ran, no torch FSDP ran, and no memory size or time was measured."
)
_TORCH_STATEMENT = (
    "Torch FSDP1 and FSDP2 sharded a toy model in CPU processes with gloo on "
    "this host, and the report compares each rank with the simulation. That "
    "is evidence of the sharding layout only. No GPU, CUDA, NCCL or second "
    "node was used, and no memory size or time was measured."
)
_SYNTHETIC_STATEMENT = (
    "A runner other than TorchRunner gave the rank receipts, so the check "
    "section shows only that the comparison, the report and the verifier "
    "agree. No torch FSDP run is in this report."
)
_BOUNDARY: Mapping[str, object] = {
    "model_states_only": True,
    "activations_modeled": False,
    "fragmentation_modeled": False,
    "gpu_used": False,
    "nccl_used": False,
    "multi_node": False,
    "memory_measured": False,
    "time_measured": False,
    "torch_fsdp_ran": False,
    "talks_watched": False,
    "ddp_two_gpu_run_done": False,
    "statement": _MODEL_STATEMENT,
}
BOUNDARIES: Mapping[str, Mapping[str, object]] = {
    MODEL_LABEL: _BOUNDARY,
    TORCH_LABEL: {**_BOUNDARY, "torch_fsdp_ran": True, "statement": _TORCH_STATEMENT},
    SYNTHETIC_LABEL: {**_BOUNDARY, "statement": _SYNTHETIC_STATEMENT},
}


def pending_learner_work(config: FsdpConfig) -> list[str]:
    """Name the work that the code cannot do for the learner."""

    work = [f"Ajay must still watch the talk {talk.title}." for talk in config.talks]
    work.append(
        "Ajay must still train a small model with DDP on 2 GPUs, measure its "
        "scaling efficiency and explain why it is not 2x."
    )
    return work


def _load(load_average: Callable[[], tuple[float, float, float]]) -> list[float]:
    values = [float(value) for value in load_average()]
    if len(values) != 3 or not all(
        math.isfinite(value) and value >= 0 for value in values
    ):
        raise FsdpLabError("a load average must be three finite values")
    return values


def check_section(
    config: FsdpConfig, path: Path, runner: Callable[[Path, int], list]
) -> dict[str, object]:
    """Run the check at every declared world size and compare each rank."""

    runs, comparisons, versions = [], [], set()
    for world_size in config.sharding.world_sizes:
        receipts = runner(path, world_size)
        if not isinstance(receipts, list) or not all(
            isinstance(item, Mapping) for item in receipts
        ):
            raise FsdpProbeError("a runner must return a list of rank receipts")
        for receipt in receipts:
            if receipt.get("backend") != "gloo" or receipt.get("device") != "cpu":
                raise FsdpProbeError("every receipt must come from CPU and gloo")
            versions.add(receipt.get("torch_version"))
        comparisons += compare_receipts(config.sharding, world_size, receipts)
        runs.append({"world_size": world_size, "receipts": list(receipts)})
    if len(versions) != 1 or not isinstance(next(iter(versions)), str):
        raise FsdpProbeError("every receipt must name one torch version")
    counts = {
        name: sum(bool(row[name]) for row in comparisons)
        for name in ("layout_matches", "loss_matches_local", "grad_layout_matches")
    }
    return {
        "runner": TORCH_RUNNER if type(runner) is TorchRunner else INJECTED_RUNNER,
        "backend": "gloo",
        "device": "cpu",
        "torch_version": next(iter(versions)),
        "world_sizes": list(config.sharding.world_sizes),
        "runs": runs,
        "comparisons": comparisons,
        "summary": {
            "comparisons": len(comparisons),
            **counts,
            "all_match": all(value == len(comparisons) for value in counts.values()),
        },
    }


def summarize(sections: Mapping[str, object]) -> dict[str, object]:
    """Name the results that a reader checks first, from the other sections."""

    memory = sections["memory"]["paper_check"]
    check = sections["torch_check"]
    return {
        "config_sha256": sections["config_sha256"],
        "paper_check_within_one_unit": memory["all_within_one_unit"],
        "paper_check_forms": memory["forms"],
        "communication_matches_paper": sections["communication"]["all_match_paper"],
        "decisions": {
            row["label"]: row["decision"] for row in sections["fit"]["decisions"]
        },
        "sharding_padding": {
            f"{item['case']}@{item['world_size']}": item["padding"]
            for item in sections["sharding"]["cases"]
        },
        "torch_check": None if check is None else check["summary"],
    }


def build_report(
    config: Path,
    *,
    clock: Callable[[], float],
    load_average: Callable[[], tuple[float, float, float]],
    runner: Callable[[Path, int], list] | None = None,
) -> dict[str, object]:
    """Build the unsealed report; with a runner, run the check first."""

    if not isinstance(config, Path):
        raise TypeError("config must be pathlib.Path")
    real = type(runner) is TorchRunner
    if real and (clock is not time.time or load_average is not os.getloadavg):
        raise FsdpLabError(
            "a torch check records the host clock and the host load averages, "
            "so it takes no injected clock or load average"
        )
    payload, declared = read_config(config)
    recorded_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(clock()))
    before = _load(load_average)
    checked = None if runner is None else check_section(declared, config, runner)
    after = _load(load_average)
    if runner is None:
        label = MODEL_LABEL
    else:
        label = TORCH_LABEL if real else SYNTHETIC_LABEL
    sections = {
        "config": declared.to_mapping(),
        "config_sha256": config_sha256(payload),
        "memory": memory_section(declared),
        "communication": communication_section(declared),
        "sharding": sharding_section(declared.sharding),
        "fit": fit_section(declared),
        "torch_check": checked,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "label": label,
        "evidence_boundary": dict(BOUNDARIES[label]),
        **sections,
        "pending_learner_work": pending_learner_work(declared),
        "recorded_at": recorded_at,
        "host": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "system": platform.system(),
        },
        "host_load": {"before": before, "after": after},
        "summary": summarize(sections),
    }


def report_digest(report: Mapping[str, object]) -> str:
    """Return the SHA-256 of the canonical report without its digest field."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    return canonical_sha256(
        {key: value for key, value in report.items() if key != DIGEST_FIELD}
    )


def seal_report(report: Mapping[str, object]) -> dict[str, object]:
    """Return a copy of an unsealed report with its SHA-256 digest added."""

    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    if DIGEST_FIELD in report:
        raise FsdpLabError("report is already sealed")
    return {**report, DIGEST_FIELD: report_digest(report)}
