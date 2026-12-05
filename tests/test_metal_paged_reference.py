import numpy
import pytest

from ai_journey.inference_paging import plan_paged_allocation
from ai_journey.metal_fused_reference import SENTINEL_BITS
from ai_journey.metal_paged_reference import (
    CORRECTNESS_STREAM,
    MEMORY_STREAM,
    DecodeLayout,
    check_groups,
    contiguous_cache,
    decode_inputs,
    decode_reference,
    dense_layout,
    gather_groups,
    kv_bytes,
    mixed_lengths,
    online_steps,
    paged_pool,
    place_blocks,
    sentinel_output,
    unscaled_exp_overflows,
)
from ai_journey.metal_paged_source import BLOCK_SIZES, HEADS, MetalPagedError, scale

RAGGED = DecodeLayout((1, 7, 9, 33, 100), 64)


def float32_decode(inputs):
    """Plain float32 decode attention, one row per sequence and head."""

    layout = inputs.layout
    d = layout.head_dim
    rows = []
    for index in range(layout.sequences):
        q, k, v = inputs.sequence(index)
        scores = numpy.einsum("hd,hld->hl", q, k).astype(numpy.float32)
        scores = scores * numpy.float32(scale(d))
        weights = numpy.exp(scores - scores.max(axis=1, keepdims=True))
        weights = weights / weights.sum(axis=1, keepdims=True)
        rows.append(numpy.einsum("hl,hld->hd", weights, v).astype(numpy.float32))
    return numpy.concatenate(rows).reshape(-1)


def test_inputs_come_from_their_own_stream_in_the_order_q_k_v():
    one = decode_inputs(86, CORRECTNESS_STREAM, 0, RAGGED, "normal")
    again = decode_inputs(86, CORRECTNESS_STREAM, 0, RAGGED, "normal")
    other = decode_inputs(86, CORRECTNESS_STREAM, 1, RAGGED, "normal")
    generator = numpy.random.default_rng([86, CORRECTNESS_STREAM, 0])

    assert one.digests() == again.digests() != other.digests()
    assert numpy.array_equal(
        one.q, generator.standard_normal(RAGGED.groups * 64, dtype=numpy.float32)
    )
    assert one.k.size == one.v.size == HEADS * RAGGED.tokens * 64
    q, k, v = one.sequence(3)
    assert (q.shape, k.shape, v.shape) == ((8, 64), (8, 33, 64), (8, 33, 64))
    offset = decode_inputs(86, CORRECTNESS_STREAM, 0, RAGGED, "offset_values")
    assert 990 < float(offset.v.mean()) < 1010
    with pytest.raises(MetalPagedError):
        decode_inputs(86, 7, 0, RAGGED, "normal")


def test_the_block_counts_and_waste_come_from_the_inference_paging_plan():
    for block in BLOCK_SIZES:
        plan = plan_paged_allocation(
            RAGGED.lengths, block_tokens=block, bytes_per_token=1
        )
        assert sum(RAGGED.blocks(block)) == plan.blocks
        assert RAGGED.paged_tokens(block)["waste_tokens"] == plan.internal_waste_tokens
    assert RAGGED.blocks(8) == (1, 1, 2, 5, 13)
    assert RAGGED.table_starts(8).tolist() == [0, 1, 2, 4, 9]
    assert RAGGED.to_mapping()["blocks"] == {"8": 22, "16": 13, "32": 9}
    assert kv_bytes(RAGGED) == 2 * 4 * HEADS * 150 * 64


def test_a_placement_shuffles_the_blocks_and_leaves_free_blocks():
    placement = place_blocks(86, CORRECTNESS_STREAM, 0, RAGGED, 8, 5)

    assert (placement.pool_blocks, placement.used, placement.free) == (27, 22, 5)
    assert len(set(placement.tables.tolist())) == 22
    assert placement.tables.tolist() != list(range(22))
    assert placement.free_ids().size == 5
    again = place_blocks(86, CORRECTNESS_STREAM, 0, RAGGED, 8, 5)
    assert numpy.array_equal(placement.tables, again.tables)
    other = place_blocks(86, CORRECTNESS_STREAM, 0, RAGGED, 16, 5)
    assert other.tables.size == 13
    with pytest.raises(MetalPagedError):
        place_blocks(86, CORRECTNESS_STREAM, 0, RAGGED, 12, 0)


@pytest.mark.parametrize("block", BLOCK_SIZES)
def test_the_pool_holds_each_block_and_sentinels_everywhere_else(block):
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 0, RAGGED, "normal")
    placement = place_blocks(86, CORRECTNESS_STREAM, 0, RAGGED, block, 4)
    k_pool, v_pool = paged_pool(inputs, placement)
    shape = (placement.pool_blocks, HEADS, block, 64)

    for pool, part in ((k_pool, 1), (v_pool, 2)):
        pool = pool.reshape(shape)
        seen = numpy.zeros(pool.shape[:3], dtype=bool)
        starts = RAGGED.table_starts(block)
        for index, length in enumerate(RAGGED.lengths):
            rows = inputs.sequence(index)[part]
            for token in range(length):
                entry = placement.tables[starts[index] + token // block]
                assert numpy.array_equal(pool[entry, :, token % block], rows[:, token])
                seen[entry, :, token % block] = True
        bits = pool[~seen].view(numpy.uint32)
        assert bits.size and numpy.all(bits == SENTINEL_BITS)
        assert numpy.all(pool[placement.free_ids()].view(numpy.uint32) == SENTINEL_BITS)


def test_the_contiguous_cache_pads_every_run_with_sentinels():
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 0, RAGGED, "normal")
    stride = RAGGED.longest + 3
    k_cache, _ = contiguous_cache(inputs, stride)
    rows = k_cache.reshape(-1, 64)
    bases = RAGGED.bases(stride)

    for index, length in enumerate(RAGGED.lengths):
        k = inputs.sequence(index)[1]
        for head in range(HEADS):
            base = int(bases[index * HEADS + head])
            assert numpy.array_equal(rows[base : base + length], k[head])
            pads = rows[base + length : base + stride].view(numpy.uint32)
            assert numpy.all(pads == SENTINEL_BITS)
    dense = decode_inputs(86, 1, 0, dense_layout(2, 64, 128), "normal")
    assert contiguous_cache(dense, 64)[0] is dense.k
    with pytest.raises(MetalPagedError):
        contiguous_cache(inputs, RAGGED.longest - 1)


def test_the_output_buffer_ends_with_guard_rows_of_sentinels():
    output = sentinel_output(RAGGED, 4)

    assert output.size == (RAGGED.groups + 4) * 64
    assert numpy.all(output.view(numpy.uint32) == SENTINEL_BITS)


def test_the_reference_adds_the_keys_in_order_and_matches_plain_float64():
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 0, RAGGED, "normal")
    reference = decode_reference(inputs)
    weights = numpy.linspace(0.0, 1.0, 9)[None, :, None]
    values = numpy.random.default_rng(3).standard_normal((1, 9, 5))
    ordered = numpy.zeros(5)
    for key in range(9):
        ordered = ordered + weights[0, key] * values[0, key]

    assert numpy.array_equal((weights * values).sum(axis=1)[0], ordered)
    for row, group in enumerate(reference.groups):
        q, k, v = inputs.sequence(int(group) // HEADS)
        head = int(group) % HEADS
        scores = k[head].astype(float) @ q[head].astype(float) * scale(64)
        weight = numpy.exp(scores - scores.max())
        plain = weight @ v[head].astype(float) / weight.sum()
        assert numpy.allclose(reference.output[row], plain, rtol=1e-12, atol=1e-14)
    assert numpy.all(reference.bound > 0)


@pytest.mark.parametrize(
    ("layout", "distribution"),
    [
        (RAGGED, "normal"),
        (DecodeLayout((1000, 2), 128), "wide_scores"),
        (DecodeLayout((64, 300), 64), "offset_values"),
    ],
)
def test_plain_float32_decode_meets_the_declared_bound(layout, distribution):
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 1, layout, distribution)
    reference = decode_reference(inputs)
    output = gather_groups(float32_decode(inputs), reference.groups, layout.head_dim)

    error = numpy.abs(output - reference.output)
    assert numpy.max(error / reference.bound) <= 1.0
    assert numpy.max(error / reference.vendor_bound) <= 1.0


def test_wide_scores_of_a_long_context_overflow_an_unscaled_exp():
    layout = DecodeLayout((2049, 1000), 64)
    inputs = decode_inputs(86, CORRECTNESS_STREAM, 2, layout, "wide_scores")

    assert unscaled_exp_overflows(decode_reference(inputs))
    plain = decode_inputs(86, CORRECTNESS_STREAM, 2, layout, "normal")
    assert not unscaled_exp_overflows(decode_reference(plain, 4))


def test_a_check_spreads_its_rows_and_keeps_both_ends():
    assert check_groups(10, None).tolist() == list(range(10))
    assert check_groups(256, 5).tolist() == [0, 64, 128, 191, 255]
    assert check_groups(8, 16).tolist() == list(range(8))
    inputs = decode_inputs(86, 1, 0, dense_layout(4, 40, 64), "normal")
    assert decode_reference(inputs, 3).groups.tolist() == [0, 16, 31]


def test_the_step_count_of_the_bound_follows_blocks_of_8_and_8_simd_groups():
    assert [online_steps(length) for length in (1, 64, 65, 8192)] == [2, 2, 3, 129]


def test_the_memory_mix_draws_its_lengths_from_the_memory_stream():
    lengths = mixed_lengths(86, 32, 2048)

    assert lengths == mixed_lengths(86, 32, 2048)
    assert len(lengths) == 32 and 1 <= min(lengths) and max(lengths) <= 2048
    assert len(set(lengths)) > 16
    generator = numpy.random.default_rng([86, MEMORY_STREAM, 0, 1])
    assert list(lengths) == generator.integers(1, 2048, 32, endpoint=True).tolist()


def test_a_layout_refuses_a_batch_out_of_bounds():
    with pytest.raises(MetalPagedError):
        DecodeLayout((), 64)
    with pytest.raises(MetalPagedError):
        DecodeLayout((8193,), 64)
    with pytest.raises(MetalPagedError):
        DecodeLayout((8,), 96)
    with pytest.raises(MetalPagedError, match="exceeds"):
        dense_layout(64, 8192, 128)
