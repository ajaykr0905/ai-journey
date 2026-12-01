import functools
import re
import threading
from types import SimpleNamespace

import numpy
import pytest

from ai_journey.kernel_metal_geometry import PipelineLimits
from ai_journey.matmul_tiled_source import HEADER
from ai_journey.metal_fused_reference import (
    SENTINEL_BITS,
    exp_probe_arguments,
    exp_probe_errors,
)
from ai_journey.metal_paged_plan import (
    KERNEL_SIDES,
    PAGED_SIDES,
    SIDES,
    TORCH_SDPA,
    side_block,
)
from ai_journey.metal_paged_reference import (
    CORRECTNESS_STREAM,
    OUTPUT_GUARD,
    DecodeLayout,
    decode_inputs,
    decode_reference,
    dense_layout,
    gather_groups,
    paged_pool,
    place_blocks,
    sentinel_output,
)
from ai_journey.metal_paged_runtime import (
    COUNTERS,
    FEWER_THREADS,
    OTHER_SIMD_WIDTH,
    OTHER_THREADGROUP_BYTES,
    READINGS,
    MetalPagedRuntime,
    MetalPagedUnavailableError,
    PagedAdmission,
    admit,
    launch,
    launch_mapping,
    require_placements,
)
from ai_journey.metal_paged_source import (
    GUARDED_K,
    GUARDED_V,
    KERNELS,
    MetalPagedError,
    require_guarded_reads,
)
from test_kernel_metal_runtime import darwin, fake_torch, importer, requires_metal

RAGGED = DecodeLayout((1, 7, 9, 33, 100, 257), 64)


@functools.cache
def paged_runtime():
    """Compile the library once per test process; call only under requires_metal."""

    return MetalPagedRuntime()


def placements(layout, free=0, seed=86, stream=CORRECTNESS_STREAM, index=0):
    return {
        side_block(side): place_blocks(
            seed, stream, index, layout, side_block(side), free
        )
        for side in PAGED_SIDES
    }


def side_cache(side, layout, chosen):
    if side in PAGED_SIDES:
        return {"placement": chosen[side_block(side)]}
    return {"stride": layout.longest + 3}


def fake_pipelines(threads=None, width=None, memory=None):
    """A torch stand-in whose library reports chosen pipeline limits."""

    threads, width, memory = threads or {}, width or {}, memory or {}

    def compile_shader(source):
        return SimpleNamespace(
            **{
                name: SimpleNamespace(
                    max_threads_per_threadgroup=threads.get(name, 1024),
                    thread_execution_width=width.get(name, 32),
                    static_thread_group_memory_length=memory.get(
                        name, KERNELS[name].threadgroup_bytes
                    ),
                )
                for name in re.findall(r"kernel void (\w+)\(", source)
            }
        )

    torch = fake_torch()
    torch.mps = SimpleNamespace(compile_shader=compile_shader)
    return torch


def test_a_host_that_is_not_macos_is_refused_before_torch_is_imported():
    with pytest.raises(MetalPagedUnavailableError, match="only on macOS"):
        MetalPagedRuntime(
            system=lambda: "Linux",
            import_module=importer(AssertionError("torch must not be imported")),
        )


def test_a_compiler_error_makes_the_host_unavailable():
    torch = fake_torch()

    def reject(source):
        raise RuntimeError("bad text")

    torch.mps = SimpleNamespace(compile_shader=reject)
    with pytest.raises(MetalPagedUnavailableError, match="rejected"):
        MetalPagedRuntime(system=darwin, import_module=importer(torch))


def test_the_runtime_reads_every_pipeline_and_the_switches():
    runtime = MetalPagedRuntime(
        system=darwin,
        import_module=importer(fake_pipelines()),
        environ={"PYTORCH_MPS_FAST_MATH": "1"},
    )

    assert set(runtime.limits) == set(KERNELS)
    assert runtime.mps_switches == {
        "PYTORCH_MPS_FAST_MATH": "1",
        "PYTORCH_MPS_PREFER_METAL": None,
    }
    assert all(verdict.admitted for verdict in admit(runtime.limits).values())


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        (PipelineLimits(128, 32, 2368), FEWER_THREADS),
        (PipelineLimits(1024, 64, 2368), OTHER_SIMD_WIDTH),
        (PipelineLimits(1024, 32, 2384), OTHER_THREADGROUP_BYTES),
        (PipelineLimits(1024, 32, 2368), None),
    ],
)
def test_a_pipeline_admits_only_the_group_width_and_memory_of_its_text(limits, reason):
    admission = PagedAdmission("paged_p1_b8_d64", limits)

    assert admission.reason == reason
    assert admission.to_mapping()["required_threads"] == 256
    assert admission.to_mapping()["declared_threadgroup_bytes"] == 2368


def test_a_refused_pipeline_stops_its_side():
    runtime = MetalPagedRuntime(
        system=darwin,
        import_module=importer(fake_pipelines(threads={"paged_c1_d64": 128})),
    )
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 0, RAGGED, "normal")

    with pytest.raises(MetalPagedError, match="paged_c1_d64 was refused"):
        runtime.run(inputs, "c1", stride=RAGGED.longest)


def test_each_side_launches_one_group_for_each_sequence_and_head():
    name, geometry = launch("p1_b16", RAGGED)

    assert name == "paged_p1_b16_d64"
    assert (geometry.groups[0], geometry.group_size[0]) == (48, 256)
    assert launch_mapping("c1", DecodeLayout((5, 9), 128))["kernel"] == "paged_c1_d128"
    assert launch_mapping("c1", RAGGED)["padding_threads"] == 0


def test_placements_must_cover_each_block_size_with_every_block():
    chosen = placements(RAGGED)

    assert require_placements(RAGGED, chosen) is chosen
    with pytest.raises(MetalPagedError, match="cover"):
        require_placements(RAGGED, {8: chosen[8]})
    other = placements(DecodeLayout((1, 7), 64))
    with pytest.raises(MetalPagedError, match="every block"):
        require_placements(RAGGED, other)


def test_the_peak_and_the_poll_count_hold_one_reading_after_the_call():
    """The second thread polls until the call ends; then one more reading follows."""

    runtime = MetalPagedRuntime(system=darwin, import_module=importer(fake_pipelines()))
    caller, ended, late = threading.current_thread(), threading.Event(), []

    def current_allocated_memory():
        late.append(ended.is_set() and threading.current_thread() is caller)
        return 7 if late[-1] else 1

    runtime._torch.mps.current_allocated_memory = current_allocated_memory
    runtime._torch.mps.driver_allocated_memory = lambda: 1
    runtime._torch.mps.synchronize = lambda: None

    peak, polls = runtime._observe(ended.set)

    assert polls == len(late)
    assert late[-1] is True and late.count(True) == 1
    assert peak == {"current_bytes": 7, "driver_bytes": 1}


@requires_metal
def test_this_gpu_admits_every_kernel_of_the_library():
    runtime = paged_runtime()

    for name, kernel in KERNELS.items():
        limits = runtime.limits[name]
        assert limits.thread_execution_width == 32
        assert limits.static_threadgroup_memory_bytes == kernel.threadgroup_bytes
        assert admit(runtime.limits)[name].admitted


@requires_metal
@pytest.mark.parametrize("head_dim", (64, 128))
@pytest.mark.parametrize("side", KERNEL_SIDES)
def test_this_gpu_keeps_the_guards_and_never_uses_a_sentinel_block(side, head_dim):
    runtime = paged_runtime()
    layout = DecodeLayout(RAGGED.lengths, head_dim)
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 0, layout, "wide_scores")
    reference = decode_reference(inputs)
    cache = side_cache(side, layout, placements(layout, free=5))

    output = runtime.run(inputs, side, **cache)
    rows = gather_groups(output, reference.groups, head_dim)
    guards = output.reshape(-1, head_dim)[layout.groups :]
    assert guards.shape[0] == OUTPUT_GUARD
    assert numpy.all(guards.view(numpy.uint32) == SENTINEL_BITS)
    assert numpy.all(numpy.isfinite(rows))
    error = numpy.abs(rows - reference.output)
    assert numpy.max(error / reference.bound) <= 1.0


@requires_metal
def test_this_gpu_gives_nan_when_a_table_names_a_free_block():
    """The negative control: the sentinel shows a read that enters the output."""

    runtime = paged_runtime()
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 0, RAGGED, "normal")
    placement = place_blocks(86, CORRECTNESS_STREAM, 0, RAGGED, 16, 3)
    k_pool, v_pool = paged_pool(inputs, placement)
    tables = placement.tables.copy()
    tables[-1] = placement.free_ids()[0]
    output = runtime._to(sentinel_output(RAGGED, OUTPUT_GUARD))
    name, geometry = launch("p1_b16", RAGGED)
    buffers = (inputs.q, k_pool, v_pool, tables, RAGGED.table_starts(16))
    runtime._functions[name](
        output,
        *(runtime._to(array) for array in buffers),
        runtime._to(RAGGED.lengths_array()),
        **geometry.launch_arguments(),
    )
    runtime.synchronize()

    rows = output.cpu().numpy().reshape(-1, 64)[: RAGGED.groups]
    assert numpy.all(numpy.isnan(rows[-8:]))
    assert numpy.all(numpy.isfinite(rows[:-8]))


@requires_metal
def test_this_gpu_shows_a_v_read_past_the_length_but_not_a_k_read():
    """Only the text rule shows that no kernel reads K past the length.

    A copy of P1 with no K guard reads the NaN of each slot past the length,
    but ``valid`` drops that score and its weight is 0, so every output stays
    finite and within its bound. A copy whose V loop runs past ``count``
    adds 0 times NaN, so every row is NaN. Each sequence of ``RAGGED`` ends
    in a partly filled block of 8 tokens, and every read stays in its block.
    """

    runtime = paged_runtime()
    name = "paged_p1_b8_d64"
    copies = {
        "k": KERNELS[name].source.replace(GUARDED_K, "if (true) {"),
        "v": KERNELS[name].source.replace(
            GUARDED_V, "for (uint t = 0u; t < 8u; ++t) {"
        ),
    }
    for text in copies.values():
        with pytest.raises(MetalPagedError):
            require_guarded_reads(text)
    library = runtime._torch.mps.compile_shader(
        HEADER
        + "".join(
            "\n" + text.replace(f"void {name}(", f"void {name}_{tag}(")
            for tag, text in copies.items()
        )
    )
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 0, RAGGED, "normal")
    reference = decode_reference(inputs)
    placement = place_blocks(86, CORRECTNESS_STREAM, 0, RAGGED, 8, 5)
    buffers = (
        inputs.q,
        *paged_pool(inputs, placement),
        placement.tables,
        RAGGED.table_starts(8),
        RAGGED.lengths_array(),
    )
    _, geometry = launch("p1_b8", RAGGED)
    rows = {}
    for tag in copies:
        output = runtime._to(sentinel_output(RAGGED, OUTPUT_GUARD))
        getattr(library, f"{name}_{tag}")(
            output,
            *(runtime._to(array) for array in buffers),
            **geometry.launch_arguments(),
        )
        runtime.synchronize()
        rows[tag] = gather_groups(output.cpu().numpy(), reference.groups, 64)

    assert numpy.all(numpy.isfinite(rows["k"]))
    assert numpy.max(numpy.abs(rows["k"] - reference.output) / reference.bound) <= 1
    assert numpy.all(numpy.isnan(rows["v"]))


@requires_metal
def test_this_gpu_meets_the_exp_probe_rule():
    runtime = paged_runtime()

    assert exp_probe_errors(runtime.exp_probe(exp_probe_arguments())).holds


@requires_metal
def test_this_gpu_binds_five_sides_and_reads_their_memory():
    runtime = paged_runtime()
    layout = dense_layout(2, 96, 64)
    inputs = decode_inputs(86, 1, 0, layout, "normal")
    reference = decode_reference(inputs, 8)

    workload = runtime.workload(inputs, placements(layout, stream=1))
    assert tuple(workload.sides) == SIDES
    for call in workload.calls:
        call()
    outputs = workload.outputs()
    for side in SIDES:
        rows = gather_groups(outputs[side], reference.groups, 64)
        bound = reference.vendor_bound if side == TORCH_SDPA else reference.bound
        assert numpy.max(numpy.abs(rows - reference.output) / bound) <= 1
    mix = DecodeLayout((5, 40, 17), 64)
    mixed = decode_inputs(86, 2, 0, mix, "normal")
    readings, results = runtime.memory(mixed, placements(mix, stream=2))
    assert tuple(readings) == tuple(results) == SIDES
    full = decode_reference(mixed)
    for side, entry in readings.items():
        assert set(entry) == {*READINGS, "polls"}
        assert entry["polls"] >= 1
        assert all(set(entry[name]) == set(COUNTERS) for name in READINGS)
        rows = gather_groups(results[side], full.groups, 64)
        bound = full.vendor_bound if side == TORCH_SDPA else full.bound
        assert numpy.max(numpy.abs(rows - full.output) / bound) <= 1


@requires_metal
def test_this_gpu_refuses_a_ragged_timing_point():
    inputs = decode_inputs(86, 1, 0, RAGGED, "normal")

    with pytest.raises(MetalPagedError, match="one length"):
        paged_runtime().workload(inputs, placements(RAGGED))
