"""Warm up and time each side of the Day 88 sweep, in rotating order.

A side is one device and one way to decode: plain greedy decoding, the
draft model at each declared ``k``, or the n-gram drafter at each ``k``.
The run builds both seeded models on the CPU, generates the reference
outputs one request at a time, and copies both models to each other
device. Each side then runs ``warmup`` untimed passes of the whole mix,
which build the MPS kernels and fill the caches. The timed passes rotate
as in the Day 87 bench: repeat ``r`` visits the sides in an order shifted
by ``r``, so a slow drift of the host load reaches the sides about
equally.

A pass serves the requests one after another through
``spec_decode_engine.serve_mix``. Before the first pass, the smallest
reference lead must be above zero, or the run stops without a report.
After the clock stops, every pass, warmup or timed, must return each
output equal to the reference token for token. Every pass of a side must
also repeat the acceptance trace of its first pass, so the trace of a side
is one fact. Otherwise the run stops without a report. The run reads the
load averages before and after each timed pass, and it checks its budget
between passes only. Both models must keep their weight digests to the
end of the run on every device.

Torch and the load-average reader load only inside the functions that
run the models, so the report and the verifier can import the records
here on a host without torch or ``os.getloadavg``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

from .gpu_ceiling_source import GpuCeilingError
from .memory_access_benchmark import timer_name
from .serve_load_bench import device_status, side_order
from .spec_decode_config import SpecDecodeConfig, SpecDecodeError
from .spec_decode_mix import build_mix

NS_PER_SECOND = 1_000_000_000
CHECK_RULE = (
    "after the clock stops, every warmup and timed pass must return each "
    "output equal to the reference token for token, and every pass of a side "
    "must repeat the acceptance trace of its first pass; the target and the "
    "draft weights must keep their SHA-256 (transformer_lab.model_fingerprint) "
    "on every device"
)


class SpecDecodeUnavailableError(SpecDecodeError):
    """Raised when this host lacks the runtime that a run needs."""


@dataclass(frozen=True)
class Side:
    """One device and one way to decode: one row of each result table."""

    device: str
    drafter: str
    draft_tokens: int

    @property
    def name(self) -> str:
        if self.drafter == "none":
            return f"{self.device}-plain"
        return f"{self.device}-{self.drafter}-k{self.draft_tokens}"


def sides_of(config: SpecDecodeConfig, devices: tuple[str, ...]) -> tuple[Side, ...]:
    """Plain, then the draft model at each k, then n-gram at each k, per device."""

    lengths = config.load.draft_tokens
    sides = []
    for device in devices:
        sides.append(Side(device, "none", 0))
        sides.extend(Side(device, "draft-model", k) for k in lengths)
        sides.extend(Side(device, "ngram", k) for k in lengths)
    return tuple(sides)


@dataclass(frozen=True)
class TimedPass:
    """One timed pass of the mix on one side, with the load around it.

    ``times`` holds ``(ttft_ns, draft_ns, verify_ns)`` for each request.
    """

    side: int
    repeat: int
    times: tuple[tuple[int, int, int], ...]
    load_before: tuple[float, float, float]
    load_after: tuple[float, float, float]


@dataclass(frozen=True)
class BenchResult:
    """Everything a run observed, as plain data that needs no torch."""

    devices: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    sides: tuple[Side, ...]
    passes: tuple[TimedPass, ...]
    traces: tuple[tuple[tuple[tuple[int, ...], tuple[int, ...]], ...], ...]
    warmup_passes: int
    checked_passes: int
    mismatched_passes: int
    reference_outputs: tuple[tuple[int, ...], ...]
    reference_margin: float
    target_sha256: str
    draft_sha256: str
    target_parameters: int
    draft_parameters: int
    timer: str
    torch_version: str
    cpu_threads: int
    elapsed_ns: int
    load_before: tuple[float, float, float]
    load_after: tuple[float, float, float]


def select_devices(
    config: SpecDecodeConfig,
    *,
    require_mps: bool = False,
    importer: Callable[[str], object] = import_module,
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Pick the declared devices that can run; name each skipped one.

    Raises ``SpecDecodeUnavailableError`` when the CPU cannot run, or when
    the caller requires MPS and MPS cannot run, so the CLI exits 3 before
    it writes anything. A config that declares no MPS cannot meet the
    requirement on any host, so that is an invalid input instead.
    """

    reason = device_status("cpu", importer)
    if reason is not None:
        raise SpecDecodeUnavailableError(f"the CPU side cannot run: {reason}")
    if require_mps and "mps" not in config.load.devices:
        raise SpecDecodeError("the run requires MPS, but the config declares no mps")
    devices, skipped = ["cpu"], []
    for device in config.load.devices[1:]:
        reason = device_status(device, importer)
        if reason is None:
            devices.append(device)
        else:
            skipped.append((device, reason))
    if require_mps and "mps" not in devices:
        raise SpecDecodeUnavailableError(
            f"the run requires MPS: {dict(skipped)['mps']}"
        )
    return tuple(devices), tuple(skipped)


def _load(reader: Callable[[], tuple[float, float, float]]) -> tuple[float, ...]:
    # gpu_ceiling_report reads os.getloadavg when it loads, so it loads here
    # and not at the top: the verifier imports this module on any host.
    from .gpu_ceiling_report import read_load_average

    try:
        return tuple(read_load_average(reader))
    except GpuCeilingError as error:
        raise SpecDecodeError(str(error)) from error


def run_bench(
    config: SpecDecodeConfig,
    *,
    devices: tuple[str, ...] = ("cpu",),
    skipped: tuple[tuple[str, str], ...] = (),
    clock: Callable[[], int] = time.perf_counter_ns,
    load_average: Callable[[], tuple[float, float, float]] | None = None,
) -> BenchResult:
    """Run the warmup and the rotated timed passes of every side.

    ``load_average=None`` reads ``os.getloadavg`` when the run starts.
    """

    if not isinstance(config, SpecDecodeConfig):
        raise TypeError("config must be a SpecDecodeConfig")
    if (
        type(devices) is not tuple
        or not devices
        or devices[0] != "cpu"
        or any(device not in config.load.devices for device in devices)
        or len(set(devices)) != len(devices)
    ):
        raise SpecDecodeError("devices must start with cpu and be declared devices")
    import torch

    from . import serve_load_engine as day87
    from . import spec_decode_engine as engine
    from .transformer_lab import model_fingerprint

    plan = config.load
    limit = plan.max_runtime_seconds * NS_PER_SECOND
    if load_average is None:
        load_average = os.getloadavg
    load_before = _load(load_average)
    started = clock()

    def check_budget() -> None:
        if clock() - started > limit:
            raise SpecDecodeError(
                f"the run passed max_runtime_seconds={plan.max_runtime_seconds}"
            )

    requests = build_mix(config)
    records = tuple(request.load_request() for request in requests)
    threads = torch.get_num_threads()
    torch.set_num_threads(plan.cpu_threads)
    try:
        target = day87.build_model(config.target)
        draft = day87.build_model(config.draft)
        digests = (model_fingerprint(target), model_fingerprint(draft))
        reference = day87.reference_outputs(target, records)
        margin = day87.reference_margin(target, records, reference)
        if not margin > 0:
            raise SpecDecodeError(
                f"the smallest reference lead must be above zero, not {margin:.6g}"
            )
        check_budget()
        models = {
            device: (day87.model_on(target, device), day87.model_on(draft, device))
            for device in devices
        }
        slot = config.slot_tokens
        engines = {
            device: (
                engine.VerifyEngine(pair[0], slot_tokens=slot),
                engine.VerifyEngine(pair[1], slot_tokens=slot),
            )
            for device, pair in models.items()
        }
        sides = sides_of(config, devices)

        def drafter(side: Side) -> object:
            if side.drafter == "draft-model":
                return engine.ModelDrafter(engines[side.device][1])
            if side.drafter == "ngram":
                return engine.NgramDrafter(config.ngram, slot)
            return None

        drafters = tuple(drafter(side) for side in sides)
        traces: list[tuple | None] = [None] * len(sides)
        checked = 0

        def serve(index: int, label: str) -> tuple[tuple[int, int, int], ...]:
            nonlocal checked
            side = sides[index]
            runs = engine.serve_mix(
                engines[side.device][0],
                drafters[index],
                requests,
                side.draft_tokens,
                clock=clock,
            )
            for number, (run, want) in enumerate(zip(runs, reference, strict=True)):
                if run.tokens != want:
                    raise SpecDecodeError(
                        f"{side.name} {label}: request {number} returned other "
                        "tokens than plain greedy decoding"
                    )
            trace = tuple((run.drafted, run.accepted) for run in runs)
            if traces[index] is None:
                traces[index] = trace
            elif traces[index] != trace:
                raise SpecDecodeError(
                    f"{side.name} {label}: the drafter changed its acceptance trace"
                )
            checked += 1
            return tuple((run.ttft_ns, run.draft_ns, run.verify_ns) for run in runs)

        for index in range(len(sides)):
            for _ in range(plan.warmup):
                serve(index, "warmup pass")
                check_budget()
        passes = []
        for repeat in range(plan.repeats):
            for index in side_order(len(sides), repeat):
                before = _load(load_average)
                times = serve(index, f"timed pass {repeat}")
                passes.append(
                    TimedPass(index, repeat, times, before, _load(load_average))
                )
                check_budget()
        elapsed = clock() - started
        for device, pair in models.items():
            for model, digest in zip(pair, digests):
                if model_fingerprint(model) != digest:
                    raise SpecDecodeError(
                        f"the weights on {device} changed during the run"
                    )
        parameters = (target.parameter_count, draft.parameter_count)
    finally:
        torch.set_num_threads(threads)
    return BenchResult(
        devices=devices,
        skipped=skipped,
        sides=sides,
        passes=tuple(passes),
        traces=tuple(traces),
        warmup_passes=plan.warmup * len(sides),
        checked_passes=checked,
        mismatched_passes=0,
        reference_outputs=reference,
        reference_margin=margin,
        target_sha256=digests[0],
        draft_sha256=digests[1],
        target_parameters=parameters[0],
        draft_parameters=parameters[1],
        timer=timer_name(clock),
        torch_version=str(torch.__version__),
        cpu_threads=plan.cpu_threads,
        elapsed_ns=elapsed,
        load_before=load_before,
        load_after=_load(load_average),
    )
