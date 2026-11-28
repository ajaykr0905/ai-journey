"""Check the sharding simulator against real torch FSDP on CPU with gloo.

``TorchRunner`` starts one owned worker process per rank. Each worker owns
a gloo process group through ``ddp_runtime.process_group``, the helper of
the DDP lab, and wraps the declared toy model once for each declared case:
FSDP1 ``FullyShardedDataParallel`` with a sharding strategy, a wrap policy
and ``use_orig_params``, or FSDP2 ``fully_shard`` on a 1-D CPU device mesh.
For each case the worker writes what torch holds on its rank: the fields of
each FlatParameter and its local values, or the shapes and the padded local
data of each FSDP2 parameter. It also runs one forward and backward pass
and records the loss beside the loss of an unwrapped copy, and the layout
of the sharded gradients.

``compare_receipts`` puts each receipt beside the record that
``fsdp_shard`` predicts. A layout match means equal fields and bit-equal
float32 values. The two losses must agree within ``LOSS_TOLERANCE``,
relative and absolute, because another BLAS build may round a gathered
matmul in another order. This is CPU and gloo evidence of the sharding
layout only: no GPU, NCCL, multi-node network, memory size or time was
measured.

The module imports torch and the DDP lab helpers only inside the functions
that run torch, so the report, the verifier and the CLI import no torch.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

from .fsdp_config import FsdpLabError, ShardCase, Sharding, read_config
from .fsdp_shard import expected_rank_record
from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import (
    canonical_json_bytes,
    loads_strict,
    read_bounded,
    write_atomic,
)

RECEIPT_SCHEMA = "ai-journey.fsdp-probe-receipt.v1"
MAX_RECEIPT_BYTES = 1024 * 1024
MAX_TIMEOUT_SECONDS = 600
LOSS_TOLERANCE = 1e-6
_SOURCE_ROOT = Path(__file__).resolve().parents[1]


class FsdpProbeError(FsdpLabError):
    """Raised when a probe input, worker receipt or comparison is invalid."""


class FsdpTorchUnavailableError(FsdpLabError):
    """Raised when this host cannot run FSDP on CPU with gloo."""


def torch_unavailable_reason() -> str | None:
    """Return why this host cannot run the check, or None when it can."""

    if importlib.util.find_spec("torch") is None:
        return "torch is not installed"
    import torch.distributed as dist

    if not dist.is_available():
        return "torch.distributed is not available in this torch build"
    if not dist.is_gloo_available():
        return "the gloo backend is not available in this torch build"
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel, fully_shard
    except ImportError as error:
        return f"torch FSDP cannot be imported: {error}"
    del FullyShardedDataParallel, fully_shard
    return None


def _value(index: int, denominator: int) -> float:
    return float(Fraction(index + 1, denominator))


def build_model(sharding: Sharding):
    """Build the toy model with the exact value (i + 1) / d in element i."""

    import torch

    layers = []
    for layer in sharding.layers:
        if layer.kind == "linear":
            layers.append(
                torch.nn.Linear(layer.in_features, layer.out_features, bias=layer.bias)
            )
        else:
            layers.append(torch.nn.LayerNorm(layer.size))
    model = torch.nn.Sequential(*layers)
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            values = torch.tensor(
                [_value(offset + i, sharding.value_denominator) for i in range(count)],
                dtype=torch.float32,
            )
            parameter.copy_(values.reshape(parameter.shape))
            offset += count
    return model


def model_input(sharding: Sharding):
    """Return the declared input rows, with the same value rule as the weights."""

    import torch

    width = sharding.layers[0].input_width
    count = sharding.input_rows * width
    values = [_value(i, sharding.value_denominator) for i in range(count)]
    return torch.tensor(values, dtype=torch.float32).reshape(sharding.input_rows, width)


def _unit_name(name: str) -> str:
    parts = [part for part in name.split(".") if part != "_fsdp_wrapped_module"]
    return ".".join(parts)


def _flat_records(wrapped) -> list[dict[str, object]]:
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    records = []
    for name, module in wrapped.named_modules():
        if not isinstance(module, FSDP) or module._handle is None:
            continue
        flat = module._handle.flat_param
        records.append(
            {
                "unit": _unit_name(name),
                "kind": "flat_parameter",
                "fqns": list(flat._fqns),
                "numels_with_padding": [
                    int(size) for size in flat._numels_with_padding
                ],
                "is_padding_mask": [bool(item) for item in flat._is_padding_mask],
                "unpadded_numel": int(flat._unpadded_unsharded_size.numel()),
                "sharded_numel": int(flat._sharded_size.numel()),
                "shard_numel_padded": int(flat._shard_numel_padded),
                "infos": [
                    [
                        bool(info.in_shard),
                        info.offset_in_shard,
                        info.numel_in_shard,
                        info.intra_param_start_idx,
                        info.intra_param_end_idx,
                    ]
                    for info in flat._shard_param_infos
                ],
                "values": flat.detach().reshape(-1).tolist(),
            }
        )
    return records


def _per_parameter_records(model, wrap: str) -> list[dict[str, object]]:
    owners = [("", model)] if wrap == "root" else list(model.named_children())
    records = []
    for name, module in owners:
        group = module._get_fsdp_state()._fsdp_param_group
        if group is None:
            continue
        records.append(
            {
                "unit": name,
                "kind": "per_parameter",
                "parameters": [
                    {
                        "shape": [int(size) for size in item._orig_size],
                        "sharded_shape": [int(size) for size in item.sharded_size],
                        "padded_shape": [
                            int(size) for size in item.padded_sharded_param_size
                        ],
                        "values": item._sharded_param_data.reshape(-1).tolist(),
                    }
                    for item in group.fsdp_params
                ],
            }
        )
    return records


def _run_case(sharding: Sharding, case: ShardCase, world_size: int, mesh):
    import torch

    model = build_model(sharding)
    reference = build_model(sharding)
    if case.api == "fsdp1":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import ShardingStrategy
        from torch.distributed.fsdp.wrap import ModuleWrapPolicy

        options = {
            "device_id": torch.device("cpu"),
            "sharding_strategy": ShardingStrategy[case.strategy],
            "use_orig_params": case.use_orig_params,
        }
        if case.wrap == "per_layer":
            options["auto_wrap_policy"] = ModuleWrapPolicy(
                {type(layer) for layer in model}
            )
        wrapped = FSDP(model, **options)
        units = _flat_records(wrapped)
    else:
        from torch.distributed.fsdp import fully_shard

        if case.wrap == "per_layer":
            for layer in model:
                fully_shard(layer, mesh=mesh)
        wrapped = fully_shard(model, mesh=mesh)
        units = _per_parameter_records(wrapped, case.wrap)
    inputs = model_input(sharding)
    loss = wrapped(inputs).sum()
    local = reference(inputs).sum()
    loss.backward()
    if case.api == "fsdp1":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        grad_layout = [
            int(module._handle.flat_param.grad.numel())
            for _, module in wrapped.named_modules()
            if isinstance(module, FSDP) and module._handle is not None
        ]
    else:
        owners = [wrapped] if case.wrap == "root" else list(wrapped.children())
        grad_layout = [
            [
                [int(size) for size in item.sharded_param.grad.to_local().shape]
                for item in owner._get_fsdp_state()._fsdp_param_group.fsdp_params
            ]
            for owner in owners
            if owner._get_fsdp_state()._fsdp_param_group is not None
        ]
    return {
        "case": case.key,
        "units": units,
        "loss": float(loss.item()),
        "local_loss": float(local.item()),
        "grad_layout": grad_layout,
    }


def run_worker(
    *,
    config: Path,
    rank: int,
    world_size: int,
    rendezvous: str,
    output: Path,
    timeout_seconds: int,
) -> dict[str, object]:
    """Wrap the toy model for every case on one rank and write the receipt."""

    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from .ddp_contracts import Topology
    from .ddp_runtime import process_group

    _, declared = read_config(config)
    sharding = declared.sharding
    with process_group(
        Topology(rank, world_size),
        rendezvous=rendezvous,
        timeout_seconds=timeout_seconds,
    ):
        mesh = init_device_mesh("cpu", (world_size,))
        cases = [_run_case(sharding, case, world_size, mesh) for case in sharding.cases]
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "rank": rank,
            "world_size": world_size,
            "backend": dist.get_backend(),
            "device": "cpu",
            "torch_version": torch.__version__,
            "cases": cases,
        }
        write_atomic(output, canonical_json_bytes(receipt) + b"\n", protected=(config,))
        dist.barrier()
    return receipt


def _read_receipt(path: Path, rank: int, world_size: int) -> dict[str, object]:
    try:
        payload = read_bounded(path, limit=MAX_RECEIPT_BYTES, label="receipt")
        receipt = loads_strict(payload, label="receipt")
    except KernelLaunchError as error:
        raise FsdpProbeError(str(error)) from error
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != RECEIPT_SCHEMA
        or receipt.get("rank") != rank
        or receipt.get("world_size") != world_size
    ):
        raise FsdpProbeError(f"rank {rank} wrote a receipt of the wrong form")
    return receipt


class TorchRunner:
    """Run the check in real owned worker processes on this host."""

    def __init__(self, timeout_seconds: int = 300) -> None:
        if type(timeout_seconds) is not int or not (
            1 <= timeout_seconds <= MAX_TIMEOUT_SECONDS
        ):
            raise FsdpProbeError(
                f"timeout_seconds must be an integer in [1, {MAX_TIMEOUT_SECONDS}]"
            )
        self.timeout_seconds = timeout_seconds

    def __call__(self, config: Path, world_size: int) -> list[dict[str, object]]:
        """Start one worker per rank, wait for all of them and read the receipts.

        A worker that fails or the deadline raises ``WorkerFailure`` or
        ``WorkerTimeout`` after every child is reaped; the message keeps the
        end of each rank log. A host that cannot run torch FSDP on CPU with
        gloo raises ``FsdpTorchUnavailableError`` before the DDP lab helpers,
        which import torch, are imported.
        """

        if not isinstance(config, Path):
            raise TypeError("config must be pathlib.Path")
        _, declared = read_config(config)
        if world_size not in declared.sharding.world_sizes:
            raise FsdpProbeError("world_size must be a declared sharding world size")
        reason = torch_unavailable_reason()
        if reason is not None:
            raise FsdpTorchUnavailableError(reason)
        from .ddp_launch import WorkerFailure, WorkerTimeout
        from .pipeline_handoff_probe import _gloo_environment, _reap

        environment = _gloo_environment()
        environment["PYTHONPATH"] = os.pathsep.join(
            item
            for item in (str(_SOURCE_ROOT), environment.get("PYTHONPATH", ""))
            if item
        )
        with tempfile.TemporaryDirectory(prefix="ai-journey-fsdp-") as temporary:
            directory = Path(temporary)
            processes = []
            logs = []
            try:
                for rank in range(world_size):
                    log = (directory / f"rank-{rank}.log").open("xb")
                    logs.append(log)
                    command = [
                        sys.executable,
                        "-m",
                        "ai_journey.fsdp_probe",
                        "--config",
                        str(config.resolve()),
                        "--rank",
                        str(rank),
                        "--world-size",
                        str(world_size),
                        "--rendezvous",
                        (directory / "rendezvous").as_uri(),
                        "--output",
                        str(directory / f"rank-{rank}.json"),
                        "--timeout-seconds",
                        str(self.timeout_seconds),
                    ]
                    processes.append(
                        subprocess.Popen(
                            command,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            env=environment,
                        )
                    )
                deadline = time.monotonic() + self.timeout_seconds
                while True:
                    statuses = [process.poll() for process in processes]
                    if any(status not in (None, 0) for status in statuses):
                        raise WorkerFailure(
                            "an FSDP probe worker failed: "
                            + _tails(directory, world_size)
                        )
                    if all(status == 0 for status in statuses):
                        break
                    if time.monotonic() >= deadline:
                        raise WorkerTimeout(
                            "the FSDP probe deadline passed: "
                            + _tails(directory, world_size)
                        )
                    time.sleep(0.05)
            finally:
                try:
                    _reap(processes)
                finally:
                    for log in logs:
                        log.close()
            return [
                _read_receipt(directory / f"rank-{rank}.json", rank, world_size)
                for rank in range(world_size)
            ]


def _tails(directory: Path, world_size: int) -> str:
    tails = []
    for rank in range(world_size):
        try:
            text = (directory / f"rank-{rank}.log").read_bytes()[-600:]
        except OSError:
            text = b""
        tails.append(f"rank {rank}: {text.decode('utf-8', 'replace').strip()}")
    return " | ".join(tails)


def same_json(left: object, right: object) -> bool:
    """Return whether two JSON values match in type and value, floats bit for bit.

    ``==`` says that True equals 1, that 2.0 equals 2 and that -0.0 equals
    0.0. A layout field matches only when its JSON types agree at every level
    and each float has the same ``float.hex`` text, which is the same bits
    for every finite float.
    """

    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            same_json(left[key], right[key]) for key in left
        )
    if type(left) is list:
        return len(left) == len(right) and all(
            same_json(item, other) for item, other in zip(left, right)
        )
    if type(left) is float:
        return left.hex() == right.hex()
    return left == right


def _expected_grad_layout(record: Mapping[str, object]) -> list[object]:
    layout = []
    for unit in record["units"]:
        if unit["kind"] == "flat_parameter":
            layout.append(unit["sharded_numel"])
        else:
            layout.append([item["sharded_shape"] for item in unit["parameters"]])
    return layout


def _finite(value: object) -> bool:
    """Return whether a JSON number is finite as a float, without a crash.

    ``math.isfinite`` raises OverflowError for an integer that no float holds.
    """

    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def losses_agree(loss: object, local: object) -> bool:
    """Return whether two finite losses agree within ``LOSS_TOLERANCE``."""

    if not (_finite(loss) and _finite(local)):
        return False
    return math.isclose(loss, local, rel_tol=LOSS_TOLERANCE, abs_tol=LOSS_TOLERANCE)


def compare_receipts(
    sharding: Sharding, world_size: int, receipts: Sequence[Mapping[str, object]]
) -> list[dict[str, object]]:
    """Put each rank's torch record beside the simulated record, case by case."""

    if type(sharding) is not Sharding:
        raise TypeError("sharding must be Sharding")
    ranks = [
        receipt.get("rank") if isinstance(receipt, Mapping) else None
        for receipt in receipts
    ]
    if ranks != list(range(world_size)):
        raise FsdpProbeError("receipts must cover every rank in order")
    rows = []
    for receipt in receipts:
        cases = receipt.get("cases")
        if not isinstance(cases, list) or [
            item.get("case") if isinstance(item, Mapping) else None for item in cases
        ] != [case.key for case in sharding.cases]:
            raise FsdpProbeError("a receipt must hold every declared case in order")
        for case, observed in zip(sharding.cases, cases):
            expected = expected_rank_record(sharding, case, world_size, receipt["rank"])
            units = observed.get("units")
            if (
                not isinstance(units, list)
                or len(units) != len(expected["units"])
                or not all(isinstance(unit, Mapping) for unit in units)
            ):
                fields = ["units"]
            else:
                fields = sorted(
                    {
                        key
                        for left, right in zip(expected["units"], units)
                        for key in set(left) | set(right)
                        if not same_json(left.get(key), right.get(key))
                    }
                )
            rows.append(
                {
                    "world_size": world_size,
                    "rank": receipt["rank"],
                    "case": case.key,
                    "layout_matches": not fields,
                    "mismatched_fields": fields,
                    "loss_matches_local": losses_agree(
                        observed.get("loss"), observed.get("local_loss")
                    ),
                    "grad_layout_matches": same_json(
                        _expected_grad_layout(expected), observed.get("grad_layout")
                    ),
                }
            )
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One rank of the Day 84 FSDP sharding check (CPU, gloo).",
        allow_abbrev=False,
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--rendezvous", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one worker rank; the supervisor reads its exit code and receipt."""

    arguments = _parser().parse_args(argv)
    run_worker(
        config=arguments.config,
        rank=arguments.rank,
        world_size=arguments.world_size,
        rendezvous=arguments.rendezvous,
        output=arguments.output,
        timeout_seconds=arguments.timeout_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
