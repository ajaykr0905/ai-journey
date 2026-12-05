"""Run the Day 86 kernels and the PyTorch attention call on the MPS device.

Importing this module never imports torch, so a host without torch can
still verify reports. ``MetalPagedRuntime`` first copies the two PyTorch
MPS switches from the environment, as the Day 76 to 82 runtimes do. It then
runs the Day 73 ``probe_metal``, which reads the operating system before it
imports torch, compiles the library through the public
``torch.mps.compile_shader`` and reads the limits of every pipeline.

A kernel launches only when its pipeline admits it (``admit``): the
pipeline allows the group size of the kernel, reports a SIMD width of 32,
and reports the static threadgroup bytes of its text. The Day 79 refusal
names apply. Every kernel launches one group of 256 threads for each
sequence and head.

The runtime takes and returns NumPy arrays, so the correctness, timing and
memory code never touch torch, and a stand-in can replace the runtime on a
host without MPS. Only ``MetalPagedRuntime`` itself makes a measured
report.

``memory`` reads the two MPS allocator counters around one side at a time,
as the Day 81 runtime does: after ``synchronize`` before the side
allocates, after it allocates and after its call, and from a second thread
that polls both counters from just before the call until the call ends.
The peak also holds one more reading after the call ends, and the poll
count includes it. A kernel side allocates its output before its call, but
the PyTorch call allocates its own output. For the PyTorch side, the
memory mix is ragged, so the side pads K and V with zeros to the longest
length and passes a boolean mask.
"""

from __future__ import annotations

import importlib
import os
import platform
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial

import numpy

from .kernel_metal_geometry import CheckedLaunch, PipelineLimits, vector_launch
from .kernel_metal_runtime import BACKEND, probe_metal
from .matmul_tiled_runtime import mps_switches, pipeline_limits
from .metal_fused_runtime import (
    FEWER_THREADS,
    OTHER_SIMD_WIDTH,
    OTHER_THREADGROUP_BYTES,
)
from .metal_paged_plan import (
    C1_SIDE,
    KERNEL_SIDES,
    PAGED_SIDES,
    SIDES,
    TORCH_SDPA,
    side_block,
    side_kernel,
)
from .metal_paged_reference import (
    OUTPUT_GUARD,
    DecodeInputs,
    DecodeLayout,
    Placement,
    contiguous_cache,
    paged_pool,
    sentinel_output,
)
from .metal_paged_source import (
    GROUP_SIZE,
    HEADS,
    KERNELS,
    PROBE_EXP,
    PROBE_GROUP,
    SIMD_WIDTH,
    MetalPagedError,
    paged_library,
    scale,
)

REFUSALS = (FEWER_THREADS, OTHER_SIMD_WIDTH, OTHER_THREADGROUP_BYTES)
COUNTERS = ("current_bytes", "driver_bytes")
READINGS = ("before", "after_allocation", "after_call", "peak_during_call")


class MetalPagedUnavailableError(MetalPagedError):
    """Raised when this host cannot compile or run the Day 86 kernels."""


@dataclass(frozen=True)
class PagedAdmission:
    """Whether one pipeline admits the group size of its kernel."""

    kernel: str
    limits: PipelineLimits

    def __post_init__(self) -> None:
        if self.kernel not in KERNELS:
            raise MetalPagedError(f"{self.kernel!r} is not a registered kernel")
        if not isinstance(self.limits, PipelineLimits):
            raise TypeError("an admission needs the limits of its pipeline")

    @property
    def reason(self) -> str | None:
        """The first refusal of the pipeline, or ``None``."""

        kernel, limits = KERNELS[self.kernel], self.limits
        if limits.max_threads_per_threadgroup < kernel.group_size:
            return FEWER_THREADS
        if limits.thread_execution_width != SIMD_WIDTH:
            return OTHER_SIMD_WIDTH
        if limits.static_threadgroup_memory_bytes != kernel.threadgroup_bytes:
            return OTHER_THREADGROUP_BYTES
        return None

    @property
    def admitted(self) -> bool:
        """Whether the kernel may launch."""

        return self.reason is None

    def to_mapping(self) -> dict[str, object]:
        """Return the verdict and the numbers behind it."""

        kernel = KERNELS[self.kernel]
        return {
            "kernel": self.kernel,
            "admitted": self.admitted,
            "reason": self.reason,
            "required_threads": kernel.group_size,
            "allowed_threads": self.limits.max_threads_per_threadgroup,
            "thread_execution_width": self.limits.thread_execution_width,
            "declared_threadgroup_bytes": kernel.threadgroup_bytes,
            "static_threadgroup_bytes": self.limits.static_threadgroup_memory_bytes,
        }


def admit(limits: Mapping[str, PipelineLimits]) -> dict[str, PagedAdmission]:
    """Return the verdict of every kernel of the library."""

    return {name: PagedAdmission(name, limits[name]) for name in KERNELS}


def launch(side: str, layout: DecodeLayout) -> tuple[str, object]:
    """Return the kernel of one kernel side with its launch geometry."""

    if not isinstance(layout, DecodeLayout):
        raise TypeError("layout must be a DecodeLayout")
    name = side_kernel(side, layout.head_dim)
    return name, vector_launch(layout.groups * GROUP_SIZE, GROUP_SIZE)


def launch_mapping(side: str, layout: DecodeLayout) -> dict[str, object]:
    """Return the launch of one kernel side as a report records it."""

    name, geometry = launch(side, layout)
    return {"kernel": name, **geometry.to_mapping()}


@dataclass(frozen=True)
class PagedWorkload:
    """One timing point's device buffers, bound as no-argument calls.

    ``sides`` holds the five sides in plan order. Each call only queues
    work; ``synchronize`` waits for it. ``outputs`` waits too and returns
    each side's latest flat O buffer.
    """

    sides: Mapping[str, Callable[[], object]]
    synchronize: Callable[[], None]
    outputs: Callable[[], Mapping[str, numpy.ndarray]]

    @property
    def calls(self) -> tuple[Callable[[], object], ...]:
        """The side calls in timing order, as the rotating timer takes them."""

        return tuple(self.sides.values())


def _compile(torch: object, source: str) -> object:
    try:
        return torch.mps.compile_shader(source)
    except RuntimeError as error:
        raise MetalPagedUnavailableError(
            f"the Metal compiler rejected the Day 86 library: {error}"
        ) from error


def _require_inputs(inputs: object) -> DecodeInputs:
    if not isinstance(inputs, DecodeInputs):
        raise TypeError("inputs must be DecodeInputs")
    return inputs


def _require_dense(inputs: DecodeInputs) -> DecodeLayout:
    layout = inputs.layout
    if not layout.dense:
        raise MetalPagedError("a timing point holds sequences of one length")
    return layout


def require_placements(
    layout: DecodeLayout, placements: object
) -> dict[int, Placement]:
    """Check one placement for each block size, each with the blocks of the batch."""

    blocks = tuple(side_block(side) for side in PAGED_SIDES)
    if type(placements) is not dict or tuple(sorted(placements)) != blocks:
        raise MetalPagedError(f"placements must cover the block sizes {blocks}")
    for block, placement in placements.items():
        if not isinstance(placement, Placement) or placement.block != block:
            raise TypeError("each placement must be a Placement of its block size")
        if placement.used != sum(layout.blocks(block)):
            raise MetalPagedError("a placement must name every block of the batch")
    return placements


class MetalPagedRuntime:
    """The compiled Day 86 library on the MPS device, NumPy arrays in and out."""

    backend = BACKEND

    def __init__(
        self,
        *,
        system: Callable[[], str] = platform.system,
        import_module: Callable[[str], object] = importlib.import_module,
        environ: Mapping[str, str] = os.environ,
    ) -> None:
        library_source = paged_library()
        self.mps_switches = mps_switches(environ)
        availability = probe_metal(system=system, import_module=import_module)
        if not availability.available:
            raise MetalPagedUnavailableError(availability.message)
        torch = import_module("torch")
        library = _compile(torch, library_source)
        self._torch = torch
        self.library_source = library_source
        self._functions = {name: getattr(library, name) for name in KERNELS}
        self.torch_version = availability.torch_version
        self.limits = {
            name: pipeline_limits(function)
            for name, function in self._functions.items()
        }

    def synchronize(self) -> None:
        """Wait until every queued MPS command has finished."""

        self._torch.mps.synchronize()

    def _to(self, array: numpy.ndarray) -> object:
        array = numpy.ascontiguousarray(array)
        if array.dtype == numpy.uint32:
            # The kernels read uint; int32 carries the same bits into torch.
            array = array.view(numpy.int32)
        return self._torch.from_numpy(array).to("mps")

    def _empty(self, count: int) -> object:
        return self._torch.empty(count, dtype=self._torch.float32, device="mps")

    def _require_admitted(self, name: str) -> None:
        verdict = admit(self.limits)[name]
        if not verdict.admitted:
            raise MetalPagedError(
                f"{name} was refused by its pipeline: {verdict.reason}"
            )

    def _kernel_side(self, side, inputs, output, q, *, placement=None, stride=None):
        """Bind one kernel side to device buffers; return its call and buffers."""

        layout = inputs.layout
        name, geometry = launch(side, layout)
        self._require_admitted(name)
        CheckedLaunch(geometry, self.limits[name])
        lengths = self._to(layout.lengths_array())
        if side in PAGED_SIDES:
            if not isinstance(placement, Placement) or placement.block != side_block(
                side
            ):
                raise MetalPagedError(f"{side} needs a placement of its block size")
            k_pool, v_pool = paged_pool(inputs, placement)
            k, v = self._to(k_pool), self._to(v_pool)
            del k_pool, v_pool
            index = (
                self._to(placement.tables),
                self._to(layout.table_starts(placement.block)),
            )
        elif side == C1_SIDE:
            if type(stride) is not int:
                raise MetalPagedError("c1 needs the stride of its contiguous cache")
            k_cache, v_cache = contiguous_cache(inputs, stride)
            k, v = self._to(k_cache), self._to(v_cache)
            del k_cache, v_cache
            index = (self._to(layout.bases(stride)),)
        else:
            raise MetalPagedError(f"{side!r} is not a kernel side")
        held = (k, v, *index, lengths)
        call = partial(
            self._functions[name],
            output,
            q,
            k,
            v,
            *index,
            lengths,
            **geometry.launch_arguments(),
        )
        return call, held

    def run(
        self,
        inputs: DecodeInputs,
        side: str,
        *,
        placement: Placement | None = None,
        stride: int | None = None,
        guard: int = OUTPUT_GUARD,
    ) -> numpy.ndarray:
        """Run one kernel side once and return its whole O buffer, guards included.

        The buffer starts as sentinels, so a store into a guard row shows.
        """

        inputs = _require_inputs(inputs)
        if side not in KERNEL_SIDES:
            raise MetalPagedError(f"{side!r} is not a kernel side")
        self._require_admitted(launch(side, inputs.layout)[0])
        output = self._to(sentinel_output(inputs.layout, guard))
        call, _ = self._kernel_side(
            side,
            inputs,
            output,
            self._to(inputs.q),
            placement=placement,
            stride=stride,
        )
        call()
        self.synchronize()
        return output.cpu().numpy()

    def exp_probe(self, arguments: numpy.ndarray) -> numpy.ndarray:
        """Run ``precise::exp`` once at each argument."""

        if (
            not isinstance(arguments, numpy.ndarray)
            or arguments.dtype != numpy.float32
            or arguments.ndim != 1
            or arguments.size % PROBE_GROUP
        ):
            raise MetalPagedError(
                f"probe arguments must be float32, a multiple of {PROBE_GROUP}"
            )
        launch_ = CheckedLaunch(
            vector_launch(arguments.size, PROBE_GROUP), self.limits[PROBE_EXP]
        )
        x = self._to(arguments)
        y = self._torch.empty_like(x)
        self._functions[PROBE_EXP](y, x, **launch_.geometry.launch_arguments())
        self.synchronize()
        return y.cpu().numpy()

    def _torch_side(self, layout: DecodeLayout, q, k, v, mask=None):
        d, length = layout.head_dim, k.numel() // (layout.groups * layout.head_dim)
        views = (
            q.view(layout.sequences, HEADS, 1, d),
            k.view(layout.sequences, HEADS, length, d),
            v.view(layout.sequences, HEADS, length, d),
        )
        attention = self._torch.nn.functional.scaled_dot_product_attention
        factor = scale(d)
        latest: dict[str, object] = {}

        def sdpa() -> None:
            latest["o"] = attention(*views, attn_mask=mask, scale=factor)

        return sdpa, latest

    def workload(
        self, inputs: DecodeInputs, placements: dict[int, Placement]
    ) -> PagedWorkload:
        """Place one point's rows on the device and bind the five sides once.

        The three pools hold the shuffled blocks of each size. C1 and the
        PyTorch call read one contiguous cache, the logical rows themselves.
        """

        inputs = _require_inputs(inputs)
        layout = _require_dense(inputs)
        placements = require_placements(layout, placements)
        q = self._to(inputs.q)
        outputs = {
            side: self._empty(layout.groups * layout.head_dim) for side in KERNEL_SIDES
        }
        sides: dict[str, Callable[[], object]] = {}
        for side in PAGED_SIDES:
            sides[side], _ = self._kernel_side(
                side, inputs, outputs[side], q, placement=placements[side_block(side)]
            )
        sides[C1_SIDE], (k, v, *_) = self._kernel_side(
            C1_SIDE, inputs, outputs[C1_SIDE], q, stride=layout.longest
        )
        sides[TORCH_SDPA], latest = self._torch_side(layout, q, k, v)

        def read() -> dict[str, numpy.ndarray]:
            self.synchronize()
            result = {side: outputs[side].cpu().numpy() for side in KERNEL_SIDES}
            result[TORCH_SDPA] = latest["o"].cpu().numpy().reshape(-1)
            return result

        return PagedWorkload(sides=sides, synchronize=self.synchronize, outputs=read)

    def _read(self) -> dict[str, int]:
        return {
            "current_bytes": int(self._torch.mps.current_allocated_memory()),
            "driver_bytes": int(self._torch.mps.driver_allocated_memory()),
        }

    def _counters(self) -> dict[str, int]:
        self.synchronize()
        return self._read()

    def _observe(self, call: Callable[[], None]) -> tuple[dict[str, int], int]:
        """Run one call while a second thread polls both counters.

        Return the peak and the count of readings. After the call ends and
        the thread stops, this thread takes one more reading, so the peak and
        the count include one reading after the call.
        """

        stop = threading.Event()
        peak = dict.fromkeys(COUNTERS, 0)
        polls = [0]

        def take() -> None:
            reading = self._read()
            for name in COUNTERS:
                peak[name] = max(peak[name], reading[name])
            polls[0] += 1

        def poll() -> None:
            while not stop.is_set():
                take()

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            call()
            self.synchronize()
        finally:
            stop.set()
            thread.join()
        take()
        return dict(peak), polls[0]

    def _padded_torch_side(self, inputs: DecodeInputs, q):
        """K and V padded with zeros to the longest length, with a boolean mask."""

        layout, torch = inputs.layout, self._torch
        d, longest = layout.head_dim, layout.longest
        caches = [numpy.zeros((layout.sequences, HEADS, longest, d), numpy.float32)]
        caches.append(numpy.zeros_like(caches[0]))
        for index, length in enumerate(layout.lengths):
            for cache, rows in zip(caches, inputs.sequence(index)[1:]):
                cache[index, :, :length] = rows
        k, v = (self._to(cache.reshape(-1)) for cache in caches)
        del caches
        visible = numpy.arange(longest)[None, :] < layout.lengths_array()[:, None]
        mask = self._to(visible.reshape(layout.sequences, 1, 1, longest))
        call, latest = self._torch_side(layout, q, k, v, mask.to(torch.bool))
        return call, latest, (k, v, mask)

    def memory(
        self, inputs: DecodeInputs, placements: dict[int, Placement]
    ) -> tuple[dict[str, dict], dict[str, numpy.ndarray]]:
        """Read both allocator counters around each side, one side at a time.

        Each side starts after ``empty_cache``, allocates its own query rows,
        K and V and index buffers, runs once under the poll and frees
        everything. A kernel side also allocates its output before the call;
        the PyTorch call allocates its own output. Return the readings and
        each side's output.
        """

        inputs = _require_inputs(inputs)
        layout = inputs.layout
        placements = require_placements(layout, placements)
        torch = self._torch
        readings, outputs = {}, {}
        for side in SIDES:
            self.synchronize()
            torch.mps.empty_cache()
            before = self._counters()
            q = self._to(inputs.q)
            if side == TORCH_SDPA:
                call, latest, held = self._padded_torch_side(inputs, q)
            else:
                output = self._empty(layout.groups * layout.head_dim)
                call, held = self._kernel_side(
                    side,
                    inputs,
                    output,
                    q,
                    placement=placements.get(side_block(side))
                    if side in PAGED_SIDES
                    else None,
                    stride=layout.longest if side == C1_SIDE else None,
                )
                latest = {"o": output}
                del output
            allocated = self._counters()
            peak, polls = self._observe(call)
            readings[side] = {
                "before": before,
                "after_allocation": allocated,
                "after_call": self._counters(),
                "peak_during_call": peak,
                "polls": polls,
            }
            outputs[side] = latest["o"].cpu().numpy().reshape(-1)
            del q, held, latest, call
            self.synchronize()
            torch.mps.empty_cache()
        return readings, outputs
