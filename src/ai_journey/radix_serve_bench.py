"""Warm up and time each side of the Day 89 sweep, in rotating order.

A side is one device, one workload, one mode and one batch size. The run
builds the seeded model on the CPU and generates the reference output of
each request alone, with ``serve_load_engine.reference_outputs``: that is
the repository's KV path with no prefix reuse. A chat turn needs the answer
of the turn before it, so the reference generator also builds the chat
prompts. The smallest reference lead of each workload must be above zero,
or the run stops before its first pass.

Each side runs ``warmup`` untimed passes first, and the first of them also
reads the memory of the tree after each tick. Every pass runs with the
cyclic garbage collector off, as ``timeit`` times, so a collection never
falls inside a tick, and each pass frees its tree when it ends. The timed
passes then rotate over all sides, with the Day 87 rule
``serve_load_bench.side_order``. After the clock stops, each pass, warmup
or timed, must return every output equal to the reference token for token,
and its admissions, hits and tree counts must equal the plan of
``radix_serve_schedule.plan_pass``. Otherwise the run stops without a
report. The run reads the load averages before and after
each timed pass, and it checks its budget between passes only. The weights
must keep their digest to the end of the run on every device.

Torch and the load-average reader load only inside the functions that run
the model, so the report and the verifier import this module on a host
without torch or ``os.getloadavg``.
"""

from __future__ import annotations

import gc
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

from .memory_access_benchmark import timer_name
from .radix_serve_config import MODES, RadixServeConfig, RadixServeError
from .radix_serve_schedule import PassPlan, plan_pass
from .radix_serve_workload import BuiltWorkload, build_workloads
from .serve_load_bench import _load, device_status, side_order
from .serve_load_config import ServeLoadError

NS_PER_SECOND = 1_000_000_000
ROTATION_RULE = (
    "each side runs its warmup passes first, untimed, in side order, and the "
    "first of them reads the memory; then repeat r visits the sides in side "
    "order shifted by r: side (r + k) mod S for k = 0 .. S - 1"
)
CHECK_RULE = (
    "after the clock stops, every warmup and timed pass must return each "
    "output equal to the reference token for token, and its admissions, hits "
    "and tree token counts must equal the plan; the model weights must keep "
    "their SHA-256 (transformer_lab.model_fingerprint) on every device"
)
LOAD_RULE = (
    "os.getloadavg(): the 1, 5 and 15 minute load averages that uptime prints, "
    "read before and after the run and before and after each timed pass"
)
MEMORY_RULE = (
    "the first warmup pass of each side runs after gc.collect() and reads, "
    "after each tick, the storage bytes of every tree tensor "
    "(Tensor.untyped_storage().nbytes()) and, on MPS, "
    "torch.mps.current_allocated_memory(), once before its first tick too"
)


class RadixServeUnavailableError(RadixServeError):
    """Raised when this host lacks the runtime that a run needs."""


@dataclass(frozen=True)
class Side:
    """One device, workload, mode and batch size: one row of each table."""

    device: str
    workload: str
    mode: str
    batch_size: int

    @property
    def name(self) -> str:
        return f"{self.device}-{self.workload}-{self.mode}-batch-{self.batch_size}"


@dataclass(frozen=True)
class TimedPass:
    """One timed pass of one side, with the load around it."""

    side: int
    repeat: int
    tick_ns: tuple[int, ...]
    load_before: tuple[float, float, float]
    load_after: tuple[float, float, float]


@dataclass(frozen=True)
class MemoryReading:
    """What the memory pass of one side read after each of its ticks."""

    tree_bytes: tuple[int, ...]
    device_bytes: tuple[int, ...] | None


@dataclass(frozen=True)
class BenchResult:
    """Everything a run observed, as plain data that needs no torch."""

    devices: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    sides: tuple[Side, ...]
    passes: tuple[TimedPass, ...]
    memory: tuple[MemoryReading, ...]
    warmup_passes: int
    checked_passes: int
    checked_sequences: int
    mismatched_sequences: int
    reference_outputs: tuple[tuple[tuple[int, ...], ...], ...]
    reference_margins: tuple[float, ...]
    model_sha256: str
    parameter_count: int
    kv_bytes_per_token: int
    slot_kv_bytes: tuple[int, ...]
    timer: str
    torch_version: str
    cpu_threads: int
    elapsed_ns: int
    load_before: tuple[float, float, float]
    load_after: tuple[float, float, float]


def all_sides(config: RadixServeConfig, devices: tuple[str, ...]) -> tuple[Side, ...]:
    """Every side of a run, in report order: device, workload, mode, batch."""

    return tuple(
        Side(device, workload.name, mode, size)
        for device in devices
        for workload in config.workloads.workloads
        for mode in MODES
        for size in config.load.batch_sizes
    )


def all_plans(
    config: RadixServeConfig, workloads: tuple[BuiltWorkload, ...]
) -> dict[tuple[str, str, int], PassPlan]:
    """The plan of every workload, mode and batch size."""

    return {
        (workload.name, mode, size): plan_pass(
            workload, size, mode, config.cache.capacity_tokens
        )
        for workload in workloads
        for mode in MODES
        for size in config.load.batch_sizes
    }


def select_devices(
    config: RadixServeConfig,
    *,
    require_mps: bool = False,
    importer: Callable[[str], object] = import_module,
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Pick the declared devices that can run; name each skipped one.

    The rules of the Day 87 lab apply, with its ``device_status``. Raises
    ``RadixServeUnavailableError`` when the CPU cannot run, or when the
    caller requires MPS and MPS cannot run, so the CLI exits 3 before it
    writes anything. A config that declares no MPS cannot meet the
    requirement on any host, so that is an invalid input.
    """

    reason = device_status("cpu", importer)
    if reason is not None:
        raise RadixServeUnavailableError(f"the CPU side cannot run: {reason}")
    if require_mps and "mps" not in config.load.devices:
        raise RadixServeError("the run requires MPS, but the config declares no mps")
    devices, skipped = ["cpu"], []
    for device in config.load.devices[1:]:
        reason = device_status(device, importer)
        if reason is None:
            devices.append(device)
        else:
            skipped.append((device, reason))
    if require_mps and "mps" not in devices:
        raise RadixServeUnavailableError(
            f"the run requires MPS: {dict(skipped)['mps']}"
        )
    return tuple(devices), tuple(skipped)


def _read_load(reader: Callable[[], tuple[float, float, float]]) -> tuple:
    try:
        return _load(reader)
    except ServeLoadError as error:
        raise RadixServeError(str(error)) from error


def _first_mismatch(
    got: tuple[tuple[int, ...], ...], want: tuple[tuple[int, ...], ...]
) -> int:
    return next(
        number
        for number, (left, right) in enumerate(zip(got, want, strict=True))
        if left != right
    )


def run_bench(
    config: RadixServeConfig,
    *,
    devices: tuple[str, ...] = ("cpu",),
    skipped: tuple[tuple[str, str], ...] = (),
    clock: Callable[[], int] = time.perf_counter_ns,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
) -> BenchResult:
    """Run the warmup and the rotated timed passes of every side.

    ``load_average=None`` reads ``os.getloadavg`` when the run starts.
    """

    if not isinstance(config, RadixServeConfig):
        raise TypeError("config must be a RadixServeConfig")
    if (
        type(devices) is not tuple
        or not devices
        or devices[0] != "cpu"
        or any(device not in config.load.devices for device in devices)
        or len(set(devices)) != len(devices)
    ):
        raise RadixServeError("devices must start with cpu and be declared devices")
    import torch

    from . import radix_serve_engine as engine
    from .serve_load_engine import (
        build_model,
        model_on,
        reference_margin,
        reference_outputs,
    )
    from .transformer_lab import model_fingerprint

    plan = config.load
    capacity = config.cache.capacity_tokens
    limit = plan.max_runtime_seconds * NS_PER_SECOND
    if load_average is None:
        load_average = os.getloadavg
    load_before = _read_load(load_average)
    started = clock()

    def check_budget() -> None:
        if clock() - started > limit:
            raise RadixServeError(
                f"the run passed max_runtime_seconds={plan.max_runtime_seconds}"
            )

    threads = torch.get_num_threads()
    torch.set_num_threads(plan.cpu_threads)
    try:
        model = build_model(config.model)
        digest = model_fingerprint(model)

        def respond(request):
            return reference_outputs(model, (request.load_request(),))[0]

        workloads = build_workloads(config, respond)
        margins = []
        for workload in workloads:
            lead = reference_margin(model, workload.load_requests(), workload.outputs)
            if not lead > 0:
                raise RadixServeError(
                    f"{workload.name}: the smallest reference lead must be above "
                    f"zero, not {lead:.6g}"
                )
            margins.append(lead)
        plans = all_plans(config, workloads)
        check_budget()
        by_name = {workload.name: workload for workload in workloads}
        models = {device: model_on(model, device) for device in devices}
        engines = {
            (device, size): engine.RadixSlotEngine(
                models[device], slots=size, slot_tokens=config.slot_tokens
            )
            for device in devices
            for size in plan.batch_sizes
        }
        sides = all_sides(config, devices)
        checked = sequences = 0

        def serve(index: int, label: str, memory: bool = False) -> engine.PassRun:
            nonlocal checked, sequences
            side = sides[index]
            workload = by_name[side.workload]
            if memory:
                gc.collect()
            gc.disable()
            try:
                run = engine.run_pass(
                    engines[(side.device, side.batch_size)],
                    workload,
                    side.mode,
                    capacity,
                    clock=clock,
                    memory=memory,
                )
            finally:
                gc.enable()
            if run.outputs != workload.outputs:
                wrong = _first_mismatch(run.outputs, workload.outputs)
                raise RadixServeError(
                    f"{side.name} {label}: request {wrong} returned other tokens "
                    "than the reference"
                )
            want = plans[(side.workload, side.mode, side.batch_size)]
            if (
                run.admitted != tuple(tick.admitted for tick in want.schedule.ticks)
                or run.hit_tokens != want.hit_tokens
                or run.tick_cached_tokens != want.tick_cached_tokens
                or run.evicted_tokens != want.evicted_tokens
            ):
                raise RadixServeError(f"{side.name} {label}: the pass left its plan")
            checked += 1
            sequences += len(run.outputs)
            return run

        memory = []
        for index, side in enumerate(sides):
            for warm in range(plan.warmup):
                run = serve(index, "warmup pass", memory=warm == 0)
                if warm == 0:
                    per_token = engines[(side.device, side.batch_size)]
                    want = tuple(
                        tokens * per_token.kv_bytes_per_token
                        for tokens in run.tick_cached_tokens
                    )
                    if run.tree_bytes != want:
                        raise RadixServeError(
                            f"{side.name}: the tree tensors hold other bytes "
                            "than their tokens need"
                        )
                    memory.append(
                        MemoryReading(
                            run.tree_bytes,
                            run.device_bytes if side.device == "mps" else None,
                        )
                    )
                check_budget()
        passes = []
        for repeat in range(plan.repeats):
            for index in side_order(len(sides), repeat):
                before = _read_load(load_average)
                run = serve(index, f"timed pass {repeat}")
                passes.append(
                    TimedPass(
                        index, repeat, run.tick_ns, before, _read_load(load_average)
                    )
                )
                check_budget()
        elapsed = clock() - started
        for device, copy in models.items():
            if model_fingerprint(copy) != digest:
                raise RadixServeError(f"the weights on {device} changed during the run")
        per_token = engines[(devices[0], plan.batch_sizes[0])].kv_bytes_per_token
        slot_bytes = tuple(
            engines[(side.device, side.batch_size)].kv_bytes for side in sides
        )
        parameter_count = model.parameter_count
    finally:
        torch.set_num_threads(threads)
    return BenchResult(
        devices=devices,
        skipped=skipped,
        sides=sides,
        passes=tuple(passes),
        memory=tuple(memory),
        warmup_passes=plan.warmup * len(sides),
        checked_passes=checked,
        checked_sequences=sequences,
        mismatched_sequences=0,
        reference_outputs=tuple(workload.outputs for workload in workloads),
        reference_margins=tuple(margins),
        model_sha256=digest,
        parameter_count=parameter_count,
        kv_bytes_per_token=per_token,
        slot_kv_bytes=slot_bytes,
        timer=timer_name(clock),
        torch_version=str(torch.__version__),
        cpu_threads=plan.cpu_threads,
        elapsed_ns=elapsed,
        load_before=load_before,
        load_after=_read_load(load_average),
    )
