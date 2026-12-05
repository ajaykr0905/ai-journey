"""Warm up and time each side of the Day 87 sweep, in rotating order.

A side is one device and one batch size. The run builds the seeded model
on the CPU, generates the reference outputs one request at a time, and
copies the model to each other device. Each side then runs ``warmup``
untimed passes of the whole mix, which build the MPS kernels and fill the
caches. The timed passes rotate: repeat ``r`` visits the sides in an order
shifted by ``r``, the rule of the Day 73 to 75 timing labs, so a slow
drift of the host load reaches the sides about equally. Inside a repeat,
each side still runs right after the same side, so the order does not
balance an effect that one pass has on the next.

A pass serves the whole mix through ``serve_load_engine.run_schedule``
and keeps the duration of each tick. Before the first pass, the smallest
reference lead must be above zero, or the run stops without a report.
After the clock stops, every pass, warmup or timed, must return each
output equal to the reference token for token, or the run stops without a
report. The run reads the load averages before and after each timed pass,
and it checks its budget between passes only, so the budget never splits
a pass. The weights must keep their digest to the end of the run on every
device.

Torch and the load-average reader load only inside the functions that
run the model, so the report and the verifier can import the records here
on a host without torch or ``os.getloadavg``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

from .gpu_ceiling_source import GpuCeilingError
from .memory_access_benchmark import timer_name
from .serve_load_config import ServeLoadConfig, ServeLoadError
from .serve_load_mix import build_mix, closed_loop_schedule

NS_PER_SECOND = 1_000_000_000
ROTATION_RULE = (
    "each side runs its warmup passes first, untimed, in side order; then "
    "repeat r visits the sides in side order shifted by r: side (r + k) mod S "
    "for k = 0 .. S - 1"
)
CHECK_RULE = (
    "after the clock stops, every warmup and timed pass must return each "
    "output equal to the reference token for token; the model weights must "
    "keep their SHA-256 (transformer_lab.model_fingerprint) on every device"
)
LOAD_RULE = (
    "os.getloadavg(): the 1, 5 and 15 minute load averages that uptime prints, "
    "read before and after the run and before and after each timed pass"
)


class ServeLoadUnavailableError(ServeLoadError):
    """Raised when this host lacks the runtime that a run needs."""


@dataclass(frozen=True)
class Side:
    """One device and one batch size: one row of each result table."""

    device: str
    batch_size: int

    @property
    def name(self) -> str:
        return f"{self.device}-batch-{self.batch_size}"


@dataclass(frozen=True)
class TimedPass:
    """One timed pass of the mix on one side, with the load around it."""

    side: int
    repeat: int
    tick_ns: tuple[int, ...]
    load_before: tuple[float, float, float]
    load_after: tuple[float, float, float]


@dataclass(frozen=True)
class BenchResult:
    """Everything a run observed, as plain data that needs no torch."""

    devices: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    sides: tuple[Side, ...]
    passes: tuple[TimedPass, ...]
    warmup_passes: int
    checked_passes: int
    mismatched_passes: int
    reference_outputs: tuple[tuple[int, ...], ...]
    reference_margin: float
    model_sha256: str
    parameter_count: int
    kv_bytes: tuple[int, ...]
    timer: str
    torch_version: str
    cpu_threads: int
    elapsed_ns: int
    load_before: tuple[float, float, float]
    load_after: tuple[float, float, float]


def side_order(count: int, repeat: int) -> tuple[int, ...]:
    """The side indexes that repeat ``repeat`` visits, in visit order."""

    if type(count) is not int or count < 1 or type(repeat) is not int or repeat < 0:
        raise ServeLoadError("side_order needs a positive count and a repeat >= 0")
    return tuple((repeat + offset) % count for offset in range(count))


def device_status(
    device: str, importer: Callable[[str], object] = import_module
) -> str | None:
    """Return ``None`` when torch can run on ``device`` here, else the reason."""

    try:
        torch = importer("torch")
    except (ImportError, OSError):
        # A torch wheel whose shared library fails to load raises OSError.
        return "torch_not_importable"
    if device == "cpu":
        return None
    if device != "mps":
        return "unsupported_device"
    if not torch.backends.mps.is_built():
        return "pytorch_without_mps"
    if not torch.backends.mps.is_available():
        return "mps_unavailable"
    return None


def select_devices(
    config: ServeLoadConfig,
    *,
    require_mps: bool = False,
    importer: Callable[[str], object] = import_module,
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Pick the declared devices that can run; name each skipped one.

    Raises ``ServeLoadUnavailableError`` when the CPU cannot run, or when
    the caller requires MPS and MPS cannot run, so the CLI exits 3 before
    it writes anything. A config that declares no MPS cannot meet the
    requirement on any host, so that is an invalid input, not a missing
    runtime.
    """

    reason = device_status("cpu", importer)
    if reason is not None:
        raise ServeLoadUnavailableError(f"the CPU side cannot run: {reason}")
    if require_mps and "mps" not in config.load.devices:
        raise ServeLoadError("the run requires MPS, but the config declares no mps")
    devices, skipped = ["cpu"], []
    for device in config.load.devices[1:]:
        reason = device_status(device, importer)
        if reason is None:
            devices.append(device)
        else:
            skipped.append((device, reason))
    if require_mps and "mps" not in devices:
        raise ServeLoadUnavailableError(f"the run requires MPS: {dict(skipped)['mps']}")
    return tuple(devices), tuple(skipped)


def _load(reader: Callable[[], tuple[float, float, float]]) -> tuple[float, ...]:
    # gpu_ceiling_report reads os.getloadavg when it loads, so it loads here
    # and not at the top: the verifier imports this module on any host.
    from .gpu_ceiling_report import read_load_average

    try:
        return tuple(read_load_average(reader))
    except GpuCeilingError as error:
        raise ServeLoadError(str(error)) from error


def run_bench(
    config: ServeLoadConfig,
    *,
    devices: tuple[str, ...] = ("cpu",),
    skipped: tuple[tuple[str, str], ...] = (),
    clock: Callable[[], int] = time.perf_counter_ns,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
) -> BenchResult:
    """Run the warmup and the rotated timed passes of every side.

    ``load_average=None`` reads ``os.getloadavg`` when the run starts.
    """

    if not isinstance(config, ServeLoadConfig):
        raise TypeError("config must be a ServeLoadConfig")
    if (
        type(devices) is not tuple
        or not devices
        or devices[0] != "cpu"
        or any(device not in config.load.devices for device in devices)
        or len(set(devices)) != len(devices)
    ):
        raise ServeLoadError("devices must start with cpu and be declared devices")
    import torch

    from . import serve_load_engine as engine
    from .transformer_lab import model_fingerprint

    plan = config.load
    limit = plan.max_runtime_seconds * NS_PER_SECOND
    if load_average is None:
        load_average = os.getloadavg
    load_before = _load(load_average)
    started = clock()

    def check_budget() -> None:
        if clock() - started > limit:
            raise ServeLoadError(
                f"the run passed max_runtime_seconds={plan.max_runtime_seconds}"
            )

    requests = build_mix(config)
    schedules = {
        size: closed_loop_schedule(requests, size, config.slot_tokens)
        for size in plan.batch_sizes
    }
    threads = torch.get_num_threads()
    torch.set_num_threads(plan.cpu_threads)
    try:
        model = engine.build_model(config.model)
        digest = model_fingerprint(model)
        reference = engine.reference_outputs(model, requests)
        margin = engine.reference_margin(model, requests, reference)
        if not margin > 0:
            raise ServeLoadError(
                f"the smallest reference lead must be above zero, not {margin:.6g}"
            )
        check_budget()
        models = {device: engine.model_on(model, device) for device in devices}
        sides = tuple(
            Side(device, size) for device in devices for size in plan.batch_sizes
        )
        engines = tuple(
            engine.SlotEngine(
                models[side.device],
                slots=side.batch_size,
                slot_tokens=config.slot_tokens,
            )
            for side in sides
        )
        checked = 0

        def serve(index: int, label: str) -> tuple[int, ...]:
            nonlocal checked
            side = sides[index]
            run = engine.run_schedule(
                engines[index], requests, schedules[side.batch_size], clock=clock
            )
            if run.outputs != reference:
                wrong = next(
                    number
                    for number, (got, want) in enumerate(
                        zip(run.outputs, reference, strict=True)
                    )
                    if got != want
                )
                raise ServeLoadError(
                    f"{side.name} {label}: request {wrong} returned other tokens "
                    "than the reference"
                )
            checked += 1
            return run.tick_ns

        for index in range(len(sides)):
            for _ in range(plan.warmup):
                serve(index, "warmup pass")
                check_budget()
        passes = []
        for repeat in range(plan.repeats):
            for index in side_order(len(sides), repeat):
                before = _load(load_average)
                ticks = serve(index, f"timed pass {repeat}")
                passes.append(
                    TimedPass(index, repeat, ticks, before, _load(load_average))
                )
                check_budget()
        elapsed = clock() - started
        for device, copy in models.items():
            if model_fingerprint(copy) != digest:
                raise ServeLoadError(f"the weights on {device} changed during the run")
        kv_bytes = tuple(item.kv_bytes for item in engines)
        parameter_count = model.parameter_count
    finally:
        torch.set_num_threads(threads)
    return BenchResult(
        devices=devices,
        skipped=skipped,
        sides=sides,
        passes=tuple(passes),
        warmup_passes=plan.warmup * len(sides),
        checked_passes=checked,
        mismatched_passes=0,
        reference_outputs=reference,
        reference_margin=margin,
        model_sha256=digest,
        parameter_count=parameter_count,
        kv_bytes=kv_bytes,
        timer=timer_name(clock),
        torch_version=str(torch.__version__),
        cpu_threads=plan.cpu_threads,
        elapsed_ns=elapsed,
        load_before=load_before,
        load_after=_load(load_average),
    )
