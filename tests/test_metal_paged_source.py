import numpy
import pytest

from ai_journey.matmul_tiled_source import BARRIER
from ai_journey.metal_paged_source import (
    BLOCK_SIZES,
    C1,
    GUARDED_K,
    GUARDED_V,
    HEAD_DIMS,
    KERNELS,
    P1,
    PROBE_EXP,
    MetalPagedError,
    PagedKernel,
    kernel_name,
    lanes_per_token,
    library_sha256,
    paged_library,
    require_body_barriers,
    require_guarded_reads,
    scale,
    scale_text,
    threadgroup_bytes,
)


def test_the_library_holds_six_paged_two_contiguous_kernels_and_the_probe():
    names = [kernel_name(P1, d, block) for d in HEAD_DIMS for block in BLOCK_SIZES]
    names += [kernel_name(C1, d) for d in HEAD_DIMS]

    assert set(KERNELS) == {*names, PROBE_EXP}
    assert paged_library().count("kernel void ") == len(KERNELS)
    assert len(library_sha256()) == 64
    for name in names:
        kernel = KERNELS[name]
        assert kernel.group_size == 256
        assert kernel.barriers == 2
        assert kernel.threadgroup_bytes == threadgroup_bytes(kernel.head_dim)
        assert f"kernel void {name}(" in paged_library()


def test_the_scale_is_the_float32_of_one_over_root_d_and_its_text_is_exact():
    assert scale(64) == 0.125
    assert scale(128) == float(numpy.float32(1 / numpy.sqrt(128.0)))
    for d in HEAD_DIMS:
        assert numpy.float32(scale_text(d).removesuffix("f")) == numpy.float32(scale(d))
        assert f"* {scale_text(d)};" in KERNELS[kernel_name(C1, d)].source
    with pytest.raises(MetalPagedError):
        scale(96)


def test_lanes_share_a_token_so_one_simd_group_covers_one_block():
    assert [lanes_per_token(block) for block in BLOCK_SIZES] == [4, 2, 1]
    assert KERNELS["paged_p1_b8_d64"].source.count("simd_shuffle_xor") == 2
    assert KERNELS["paged_p1_b16_d64"].source.count("simd_shuffle_xor") == 1
    assert "simd_shuffle_xor" not in KERNELS["paged_p1_b32_d64"].source
    with pytest.raises(MetalPagedError):
        lanes_per_token(64)


def _body(name):
    text = KERNELS[name].source
    return text[text.index(") {\n") :].splitlines()


@pytest.mark.parametrize("d", HEAD_DIMS)
def test_p1_at_32_tokens_and_c1_differ_only_by_the_block_table(d):
    paged = _body(kernel_name(P1, d, 32))
    contiguous = _body(kernel_name(C1, d))
    only_paged = [line.strip() for line in paged if line not in contiguous]
    only_contiguous = [line.strip() for line in contiguous if line not in paged]

    assert only_paged == [
        "uint first = table_starts[seq];",
        "uint physical = tables[first + block];",
        "uint rows = (physical * 8u + head) * 32u;",
    ]
    assert only_contiguous == [
        "uint base = bases[group];",
        "uint rows = base + block * 32u;",
    ]


def test_every_barrier_sits_at_the_top_level_of_the_body():
    for kernel in KERNELS.values():
        assert require_body_barriers(kernel.source) == kernel.barriers
    text = KERNELS["paged_c1_d64"].source
    loop = "    for (uint block = simd_group; block < blocks; block += 8u) {\n"
    moved = text.replace(loop, loop + f"        {BARRIER}\n", 1)

    with pytest.raises(MetalPagedError, match="inside a block"):
        require_body_barriers(moved)
    with pytest.raises(MetalPagedError, match="not closed"):
        require_body_barriers("kernel void x() {\n")


def test_every_k_and_v_read_sits_under_its_guard():
    for name, kernel in KERNELS.items():
        if name != PROBE_EXP:
            assert require_guarded_reads(kernel.source) == 2
    text = KERNELS["paged_p1_b16_d128"].source
    unguarded = text.replace(GUARDED_K, "if (true) {")
    with pytest.raises(MetalPagedError, match="K is not guarded"):
        require_guarded_reads(unguarded)
    unguarded = text.replace(GUARDED_V, "for (uint t = 0u; t < 16u; ++t) {")
    with pytest.raises(MetalPagedError, match="V is not inside"):
        require_guarded_reads(unguarded)


def test_a_kernel_record_refuses_a_wrong_name_count_or_text():
    kernel = KERNELS["paged_p1_b8_d64"]
    fields = dict(kernel.__dict__)

    with pytest.raises(MetalPagedError, match="barrier count"):
        PagedKernel(**{**fields, "barriers": 1})
    with pytest.raises(MetalPagedError, match="variant and shape"):
        PagedKernel(**{**fields, "block": 16})
    with pytest.raises(MetalPagedError, match="does not define"):
        PagedKernel(**{**fields, "source": "// nothing\n"})
    with pytest.raises(MetalPagedError):
        kernel_name(C1, 64, 32)
    mapping = kernel.to_mapping()
    assert mapping["source_sha256"] == kernel.source_sha256
    assert (mapping["head_dim"], mapping["block"]) == (64, 8)
