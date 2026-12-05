"""Seeded decode inputs, block placements, cache layouts, the reference and the bound.

A decode batch lists the context length ``L`` of each sequence. Each
sequence has ``HEADS = 8`` heads, and each head has one query row and ``L``
rows of K and of V, with ``D`` floats in a row. The logical K holds the
rows sequence by sequence, then head by head, then token by token, and V
holds them in the same order.

Two layouts hold the same logical rows:

- The paged pool. A block of ``B`` tokens holds those tokens for all heads,
  in the order block, head, token, value. A placement draws a shuffled
  physical id for each logical block from its own stream, and the pool may
  hold free blocks that no table names. Every free block and every slot
  past the length in a last block holds the quiet-NaN sentinel, so a kernel
  that puts one of those values in the score of a token inside the length,
  or in the weighted sum of V, gives NaN.
- The contiguous cache. The rows of each sequence and head sit in one run
  of ``stride`` rows, with ``stride`` at least the longest length. Every
  pad row holds the sentinel too.

The O buffer holds one row for each sequence and head and then
``guard`` guard rows. Every row starts as the sentinel, and a correct
kernel keeps the sentinel in each guard row.

Every case, point and memory mix draws from its own stream,
``numpy.random.default_rng([seed, stream, index])``, in the order Q, K, V.
A placement draws from ``default_rng([seed, stream, index, block])``. The
lengths of the memory mix draw from a separate generator,
``default_rng([seed, MEMORY_STREAM, 0, 1])``. So a run and the verifier
rebuild identical lengths, inputs and tables.

The reference is float64 from the float32 inputs, with the float32 scale.
The scores add the ``D`` products in column order, the exp is the Day 79
``exp64``, and the weighted sums add the keys in order, so every IEEE host
gives the same bits. The declared bound is the Day 81 perturbation bound
with the step count of these kernels, and it assumes the exp error that the
probe measures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy

from .inference_paging import plan_paged_allocation
from .kernel_metal_reference import MAX_SEED
from .metal_flash_reference import (
    FLOAT32_LOG_MAX,
    NORMAL,
    OFFSET_VALUES,
    REFERENCE_UNIT,
    VENDOR_FLOOR,
    VENDOR_UNIT,
    WIDE_SCORES,
    gamma,
    power,
    uint32_sha256,
)
from .metal_fused_reference import (
    FLOOR,
    FLUSH,
    SENTINEL_BITS,
    UNIT,
    exp64,
    exp_growth,
    float32_sha256,
)
from .metal_paged_source import (
    BLOCK_SIZES,
    CHUNK,
    FLOAT32_BYTES,
    HEAD_DIMS,
    HEADS,
    SIMD_GROUPS,
    MetalPagedError,
    require_size,
    scale,
)

CORRECTNESS_STREAM = 0
BENCHMARK_STREAM = 1
MEMORY_STREAM = 2
STREAMS = (CORRECTNESS_STREAM, BENCHMARK_STREAM, MEMORY_STREAM)
MAX_INDEX = 63
MAX_SEQUENCES = 64
MAX_LENGTH = 8192
MAX_FREE_BLOCKS = 4096
MAX_GUARD = 16
MAX_PAD = 64
MAX_KV_ELEMENTS = 1 << 26
OUTPUT_GUARD = 4
CONTIGUOUS_PAD = 3
SMALLEST_BLOCK = min(BLOCK_SIZES)
DISTRIBUTIONS = {
    NORMAL: "q, k and v from a standard normal, drawn as float32",
    WIDE_SCORES: (
        "q and k from 5 times a standard normal and v from a standard normal, "
        "drawn in float64 and rounded to float32; the scores of long contexts "
        "reach past 88.7, where a float32 exp with no max subtraction overflows"
    ),
    OFFSET_VALUES: (
        "q and k from a standard normal, drawn as float32, and v from 1000 plus "
        "a standard normal, rounded to float32"
    ),
}
REFERENCE = (
    "float64 decode attention of the float32 inputs for each sequence and head: "
    "s = scale * sum_c q_c k_c in column order with the float32 scale of the "
    "head dimension, the max over the keys, w = exp64(s - max), and o = sum_j "
    "w_j v_j / sum_j w_j with the keys added in order"
)
BOUND = (
    "|o - o_ref| <= a (2 E / (1 - E) (1 + u) + u + R) + 4 (L + 2 T + 2) 2**-126 "
    "vmax + 2**-125 for each output value, where a = sum_j P_j |v_jc|, vmax = "
    "max_j |v_jc|, E = (1 + A)(1 + gamma_(L + 2 T + 64)) - 1, A = exp(D) (1 + "
    "EXP_ERROR)**(T + 1) (1 + u)**(2 T + 2) - 1, D = 2 (g + r) + 2 u (S + 2 g), "
    "g = gamma_(d + 2) * scale * |q| max_j |k_j| for the head dimension d, r = "
    "the same with the unit 2**-53, S = max - min of the float64 scores, T = "
    "ceil(ceil(L / 8) / 8) + 1 online steps, u = 2**-24, EXP_ERROR = 4 * "
    "2**-23 and R = 4 gamma_(L + 70) for the unit 2**-53; one bound covers P1 "
    "at every block size and C1, because P1 at 8 tokens has the most steps"
)
VENDOR_BOUND = (
    "|o - o_ref| <= 2**-14 a + 2**-100 for each output value of "
    "torch.nn.functional.scaled_dot_product_attention: a sanity bound only, "
    "because PyTorch names no kernel and no derived bound applies"
)


def _blocks_of(length: int, block: int) -> int:
    return -(-length // block)


def online_steps(length: int) -> int:
    """The step count T of the bound: blocks of 8 per SIMD group, plus the merge."""

    return _blocks_of(_blocks_of(length, SMALLEST_BLOCK), SIMD_GROUPS) + 1


@dataclass(frozen=True)
class DecodeLayout:
    """The context length of each sequence of one batch, and the head dimension."""

    lengths: tuple[int, ...]
    head_dim: int

    def __post_init__(self) -> None:
        if (
            type(self.lengths) is not tuple
            or not 1 <= len(self.lengths) <= MAX_SEQUENCES
        ):
            raise MetalPagedError(f"a batch holds 1 to {MAX_SEQUENCES} sequences")
        for length in self.lengths:
            require_size(length, "context length", 1, MAX_LENGTH)
        if self.head_dim not in HEAD_DIMS:
            raise MetalPagedError(f"head_dim must be one of {HEAD_DIMS}")
        if self.kv_elements > MAX_KV_ELEMENTS:
            raise MetalPagedError(
                f"a batch of {self.kv_elements} K floats exceeds {MAX_KV_ELEMENTS}"
            )

    @property
    def sequences(self) -> int:
        """The sequences of the batch."""

        return len(self.lengths)

    @property
    def groups(self) -> int:
        """The query rows: one for each sequence and head."""

        return self.sequences * HEADS

    @property
    def tokens(self) -> int:
        """The tokens of every sequence."""

        return sum(self.lengths)

    @property
    def longest(self) -> int:
        """The longest context."""

        return max(self.lengths)

    @property
    def dense(self) -> bool:
        """Whether every sequence has one length."""

        return len(set(self.lengths)) == 1

    @property
    def kv_elements(self) -> int:
        """The floats of the logical K, and of the logical V."""

        return HEADS * self.tokens * self.head_dim

    def blocks(self, block: int) -> tuple[int, ...]:
        """The logical blocks of each sequence at one block size."""

        return tuple(_blocks_of(length, block) for length in self.lengths)

    def table_starts(self, block: int) -> numpy.ndarray:
        """The first table entry of each sequence, as the uint32 array kernels read."""

        counts = numpy.asarray(self.blocks(block), dtype=numpy.int64)
        return numpy.concatenate(([0], numpy.cumsum(counts)[:-1])).astype(numpy.uint32)

    def lengths_array(self) -> numpy.ndarray:
        """The context lengths, as the uint32 array kernels read."""

        return numpy.asarray(self.lengths, dtype=numpy.uint32)

    def bases(self, stride: int) -> numpy.ndarray:
        """The first contiguous row of each sequence and head, as uint32."""

        return (numpy.arange(self.groups, dtype=numpy.int64) * stride).astype(
            numpy.uint32
        )

    def paged_tokens(self, block: int) -> dict[str, int]:
        """The slots of whole blocks, from the ``inference_paging`` plan."""

        plan = plan_paged_allocation(
            self.lengths, block_tokens=block, bytes_per_token=1
        )
        return {
            "blocks": plan.blocks,
            "allocated_tokens": plan.allocated_tokens,
            "waste_tokens": plan.internal_waste_tokens,
        }

    def to_mapping(self) -> dict[str, object]:
        """Return the layout as a report records it, the lengths by digest."""

        return {
            "sequences": self.sequences,
            "heads": HEADS,
            "head_dim": self.head_dim,
            "groups": self.groups,
            "tokens": self.tokens,
            "shortest": min(self.lengths),
            "longest": self.longest,
            "dense": self.dense,
            "blocks": {str(block): sum(self.blocks(block)) for block in BLOCK_SIZES},
            "lengths_sha256": uint32_sha256(self.lengths_array()),
        }


def dense_layout(sequences: int, length: int, head_dim: int) -> DecodeLayout:
    """A batch of ``sequences`` sequences of ``length`` tokens."""

    require_size(sequences, "sequences", 1, MAX_SEQUENCES)
    return DecodeLayout((length,) * sequences, head_dim)


def _generator(seed: int, stream: int, index: int, *extra: int):
    require_size(seed, "seed", 0, MAX_SEED)
    if stream not in STREAMS:
        raise MetalPagedError(f"stream must be one of {STREAMS}")
    require_size(index, "index", 0, MAX_INDEX)
    return numpy.random.default_rng([seed, stream, index, *extra])


def mixed_lengths(seed: int, sequences: int, max_length: int) -> tuple[int, ...]:
    """Draw the memory mix: ``sequences`` lengths uniform from 1 to ``max_length``.

    The lengths come from their own generator,
    ``default_rng([seed, MEMORY_STREAM, 0, 1])``. The inputs of the mix come
    from ``default_rng([seed, MEMORY_STREAM, 0])``, so no draw of the
    lengths changes the inputs.
    """

    require_size(sequences, "sequences", 2, MAX_SEQUENCES)
    require_size(max_length, "max_length", 2, MAX_LENGTH)
    generator = _generator(seed, MEMORY_STREAM, 0, 1)
    drawn = generator.integers(1, max_length, size=sequences, endpoint=True)
    return tuple(int(length) for length in drawn)


@dataclass(frozen=True)
class DecodeInputs:
    """The Q rows and the logical K and V rows of one batch."""

    layout: DecodeLayout
    q: numpy.ndarray
    k: numpy.ndarray
    v: numpy.ndarray

    def digests(self) -> dict[str, str]:
        """Hash the three inputs as a report records them."""

        return {
            "q_sha256": float32_sha256(self.q),
            "k_sha256": float32_sha256(self.k),
            "v_sha256": float32_sha256(self.v),
        }

    def offsets(self) -> numpy.ndarray:
        """The first logical K row of each sequence."""

        rows = HEADS * numpy.asarray(self.layout.lengths, dtype=numpy.int64)
        return numpy.concatenate(([0], numpy.cumsum(rows)[:-1]))

    def sequence(self, index: int) -> tuple[numpy.ndarray, ...]:
        """Return the q rows (8 x D) and the K and V rows (8 x L x D) of a sequence."""

        layout = self.layout
        d, length = layout.head_dim, layout.lengths[index]
        start = int(self.offsets()[index])
        rows = slice(start, start + HEADS * length)
        q = self.q.reshape(-1, d)[index * HEADS : (index + 1) * HEADS]
        k = self.k.reshape(-1, d)[rows].reshape(HEADS, length, d)
        v = self.v.reshape(-1, d)[rows].reshape(HEADS, length, d)
        return q, k, v


def _draw(generator, queries: int, keys: int, distribution: str):
    if distribution == WIDE_SCORES:
        q = (5.0 * generator.standard_normal(queries)).astype(numpy.float32)
        k = (5.0 * generator.standard_normal(keys)).astype(numpy.float32)
        return q, k, generator.standard_normal(keys, dtype=numpy.float32)
    q = generator.standard_normal(queries, dtype=numpy.float32)
    k = generator.standard_normal(keys, dtype=numpy.float32)
    if distribution == OFFSET_VALUES:
        return q, k, (1000.0 + generator.standard_normal(keys)).astype(numpy.float32)
    return q, k, generator.standard_normal(keys, dtype=numpy.float32)


def decode_inputs(
    seed: int, stream: int, index: int, layout: DecodeLayout, distribution: str
) -> DecodeInputs:
    """Draw one batch's Q, K and V from its own stream."""

    if not isinstance(layout, DecodeLayout):
        raise TypeError("layout must be a DecodeLayout")
    if distribution not in DISTRIBUTIONS:
        raise MetalPagedError(f"distribution must be one of {', '.join(DISTRIBUTIONS)}")
    generator = _generator(seed, stream, index)
    q, k, v = _draw(
        generator, layout.groups * layout.head_dim, layout.kv_elements, distribution
    )
    return DecodeInputs(layout, q, k, v)


def sentinel(count: int) -> numpy.ndarray:
    """Return ``count`` quiet-NaN sentinels with fixed bits."""

    return numpy.full(count, SENTINEL_BITS, dtype=numpy.uint32).view(numpy.float32)


@dataclass(frozen=True)
class Placement:
    """The physical block of each logical block at one block size, in a pool."""

    block: int
    pool_blocks: int
    tables: numpy.ndarray

    @property
    def used(self) -> int:
        """The blocks that a table names."""

        return int(self.tables.size)

    @property
    def free(self) -> int:
        """The blocks that no table names; each holds the sentinel."""

        return self.pool_blocks - self.used

    def free_ids(self) -> numpy.ndarray:
        """The physical ids of the free blocks, in increasing order."""

        mask = numpy.ones(self.pool_blocks, dtype=bool)
        mask[self.tables.astype(numpy.int64)] = False
        return numpy.flatnonzero(mask)

    def to_mapping(self) -> dict[str, object]:
        """Return the placement as a report records it, the table by digest."""

        return {
            "block": self.block,
            "pool_blocks": self.pool_blocks,
            "used_blocks": self.used,
            "free_blocks": self.free,
            "tables_sha256": uint32_sha256(self.tables),
        }


def place_blocks(
    seed: int,
    stream: int,
    index: int,
    layout: DecodeLayout,
    block: int,
    free_blocks: int,
) -> Placement:
    """Shuffle every logical block of a batch, and the free blocks, into one pool."""

    if not isinstance(layout, DecodeLayout):
        raise TypeError("layout must be a DecodeLayout")
    if block not in BLOCK_SIZES:
        raise MetalPagedError(f"block must be one of {BLOCK_SIZES}")
    require_size(free_blocks, "free_blocks", 0, MAX_FREE_BLOCKS)
    used = sum(layout.blocks(block))
    order = _generator(seed, stream, index, block).permutation(used + free_blocks)
    return Placement(block, used + free_blocks, order[:used].astype(numpy.uint32))


def paged_pool(
    inputs: DecodeInputs, placement: Placement
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Write the logical K and V into a pool of sentinel blocks; return both flat."""

    layout, block = inputs.layout, placement.block
    d = layout.head_dim
    shape = (placement.pool_blocks, HEADS, block, d)
    pools = [sentinel(placement.pool_blocks * HEADS * block * d).reshape(shape)]
    pools.append(sentinel(pools[0].size).reshape(shape))
    starts = layout.table_starts(block).astype(numpy.int64)
    tables = placement.tables.astype(numpy.int64)
    for index, length in enumerate(layout.lengths):
        count = -(-length // block)
        ids = tables[starts[index] : starts[index] + count]
        for pool, rows in zip(pools, inputs.sequence(index)[1:]):
            padded = sentinel(HEADS * count * block * d).reshape(HEADS, -1, d)
            padded[:, :length] = rows
            pool[ids] = padded.reshape(HEADS, count, block, d).transpose(1, 0, 2, 3)
    return pools[0].reshape(-1), pools[1].reshape(-1)


def contiguous_cache(
    inputs: DecodeInputs, stride: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Write the logical K and V into runs of ``stride`` rows; return both flat."""

    layout = inputs.layout
    d = layout.head_dim
    require_size(stride, "stride", layout.longest, layout.longest + MAX_PAD)
    if layout.dense and stride == layout.longest:
        return inputs.k, inputs.v
    caches = [sentinel(layout.groups * stride * d).reshape(-1, HEADS, stride, d)]
    caches.append(sentinel(caches[0].size).reshape(caches[0].shape))
    for index, length in enumerate(layout.lengths):
        for cache, rows in zip(caches, inputs.sequence(index)[1:]):
            cache[index, :, :length] = rows
    return caches[0].reshape(-1), caches[1].reshape(-1)


def sentinel_output(layout: DecodeLayout, guard: int) -> numpy.ndarray:
    """Return an O buffer of sentinels: one row per sequence and head, then guards."""

    require_size(guard, "guard rows", 0, MAX_GUARD)
    return sentinel((layout.groups + guard) * layout.head_dim)


def check_groups(groups: int, count: int | None) -> numpy.ndarray:
    """The query rows that a check compares: all, or ``count`` spread evenly.

    ``count`` rows spread evenly from row 0 to the last row keep both ends.
    """

    require_size(groups, "groups", 1, HEADS * MAX_SEQUENCES)
    if count is None or count >= groups:
        return numpy.arange(groups, dtype=numpy.int64)
    require_size(count, "check groups", 2, groups)
    return numpy.unique(numpy.rint(numpy.linspace(0, groups - 1, count))).astype(
        numpy.int64
    )


@dataclass(frozen=True)
class DecodeReference:
    """The float64 output of the checked rows, with the bound of each value.

    ``groups`` lists the checked rows (sequence times 8 plus head) in order.
    ``output``, ``bound`` and ``vendor_bound`` hold one row of D values for
    each.
    """

    groups: numpy.ndarray
    output: numpy.ndarray
    bound: numpy.ndarray
    vendor_bound: numpy.ndarray
    max_score: float


def _norms(rows: numpy.ndarray) -> numpy.ndarray:
    total = numpy.zeros(rows.shape[:-1], dtype=numpy.float64)
    for column in range(rows.shape[-1]):
        total = total + rows[..., column] * rows[..., column]
    return numpy.sqrt(total)


def _head(q, k, v, factor: float):
    """Return the output, the bound and the largest score of one sequence and head."""

    length, d = k.shape
    steps = online_steps(length)
    q64, k64, v64 = (array.astype(numpy.float64) for array in (q, k, v))
    scores = numpy.zeros(length, dtype=numpy.float64)
    for column in range(d):
        scores = scores + q64[column] * k64[:, column]
    scores = scores * factor
    top, bottom = scores.max(), scores.min()
    weights = exp64(scores - top)
    magnitudes = numpy.abs(v64)
    extended = numpy.concatenate((v64, magnitudes, numpy.ones((length, 1))), axis=1)
    sums = (weights[None, :, None] * extended[None, :, :]).sum(axis=1)[0]
    output = sums[:d] / sums[-1]
    mean = sums[d:-1] / sums[-1]
    product = factor * float(_norms(q64[None])[0]) * float(_norms(k64).max())
    g = gamma(d + 2) * product
    r = gamma(d + 2, REFERENCE_UNIT) * product
    shift = 2.0 * (g + r) + 2.0 * UNIT * ((top - bottom) + 2.0 * g)
    growth = exp_growth(steps + 1) * power(1.0 + UNIT, 2 * steps + 2)
    a = float(exp64(numpy.asarray([shift]))[0]) * growth - 1.0
    e = (1.0 + a) * (1.0 + gamma(length + 2 * steps + 64)) - 1.0
    if not e < 0.5:
        raise MetalPagedError("the decode bound is too weak to use")
    relative = 2.0 * e / (1.0 - e) * (1.0 + UNIT) + UNIT
    relative = relative + 4.0 * gamma(length + 70, REFERENCE_UNIT)
    tail = 4.0 * (length + 2 * steps + 2) * FLUSH * magnitudes.max(axis=0) + FLOOR
    bound = mean * relative + tail
    vendor = VENDOR_UNIT * mean + VENDOR_FLOOR
    return output, bound, vendor, float(top)


def decode_reference(inputs: DecodeInputs, count: int | None = None) -> DecodeReference:
    """Compute the float64 output of the checked rows, with their bounds.

    ``count=None`` checks every row; a count checks that many rows, spread by
    ``check_groups``.
    """

    if not isinstance(inputs, DecodeInputs):
        raise TypeError("inputs must be DecodeInputs")
    layout = inputs.layout
    factor = scale(layout.head_dim)
    chosen = check_groups(layout.groups, count)
    wanted = set(chosen.tolist())
    rows = {}
    for sequence in sorted({group // HEADS for group in wanted}):
        q, k, v = inputs.sequence(sequence)
        if not all(numpy.all(numpy.isfinite(array)) for array in (q, k, v)):
            raise MetalPagedError("every input must be finite")
        for head in range(HEADS):
            group = sequence * HEADS + head
            if group in wanted:
                rows[group] = _head(q[head], k[head], v[head], factor)
    ordered = [rows[int(group)] for group in chosen]
    return DecodeReference(
        groups=chosen,
        output=numpy.stack([row[0] for row in ordered]),
        bound=numpy.stack([row[1] for row in ordered]),
        vendor_bound=numpy.stack([row[2] for row in ordered]),
        max_score=max(row[3] for row in ordered),
    )


def unscaled_exp_overflows(reference: DecodeReference) -> bool:
    """Whether a float32 exp of the largest score, with no max subtracted, overflows."""

    return not reference.max_score < FLOAT32_LOG_MAX


def gather_groups(buffer: numpy.ndarray, groups, head_dim: int) -> numpy.ndarray:
    """Return the checked rows of a flat O buffer as an r x D array."""

    return buffer.reshape(-1, head_dim)[groups]


def kv_bytes(layout: DecodeLayout) -> int:
    """The bytes of the logical K and V: what any decode must read once."""

    return 2 * FLOAT32_BYTES * layout.kv_elements


def chunks_of(length: int) -> int:
    """The chunks of 32 tokens that C1 steps through."""

    return _blocks_of(length, CHUNK)
