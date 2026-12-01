"""Metal Shading Language source of the Day 86 paged-attention decode kernels.

Curriculum Day 86 follows the SOSP '23 talk "Efficient Memory Management
for LLM Serving with PagedAttention" and the PyTorch talk "vLLM: Easy,
Fast, and Cheap LLM Serving for Everyone" by Woosuk Kwon. vLLM has no
Metal build, so this lab writes the decode step of attention in Metal and
runs it on the Apple GPU through ``torch.mps.compile_shader``.

Decode attention takes one new query token for each sequence and head and
reads the whole K and V cache of that sequence and head. Each batch holds
``HEADS = 8`` heads, and a row of Q, K, V or O holds ``D`` floats, with
``D`` 64 or 128. The scale is ``1 / sqrt(D)`` rounded to float32: 0.125 for
64, which is exact, and 0.088388346 for 128.

- P1, paged decode. K and V live in a pool of physical blocks of 8, 16 or
  32 tokens. One block holds those tokens for all 8 heads, in the order
  block, head, token, value, as vLLM stores a block. A block table lists
  the physical block of each logical block of a sequence, so the blocks of
  one sequence can sit anywhere in the pool and in any order.
- C1, contiguous decode. K and V of each sequence and head sit in one run
  of rows, padded to a common stride. C1 is P1 with chunks of 32 tokens in
  place of blocks and an address in place of the table read, so P1 at 32
  tokens and C1 differ only by the block table.

One threadgroup of 256 threads takes one sequence and head. Each of its 8
SIMD groups takes every eighth block. For a block of B tokens, ``32 / B``
lanes share one token: each lane adds its part of the dot product with
``fma``, and ``simd_shuffle_xor`` adds the parts. Each SIMD group keeps a
running max ``m``, a running sum ``l`` and an output ``acc`` (online
softmax) and rescales them when the max grows. At the end, the 8 SIMD
groups put their state in threadgroup memory, and one thread for each
output value merges the 8 states.

These rules keep each kernel correct and its declared bound valid:

- Every barrier is at the top level of the kernel body, so every thread of
  the group reaches every barrier. ``require_body_barriers`` checks each
  text.
- Every read of K sits inside ``if (valid) {``, and every read of V sits
  inside the loop over the ``count`` tokens of the block that hold a
  token. ``require_guarded_reads`` checks each text. So a free block of the
  pool, a slot past the length in a last block and a pad row are never
  read.
- ``precise::exp`` and ``precise::divide`` fix the math whatever the
  compile options are. A probe kernel lets a run measure the error of
  ``precise::exp`` that the bound assumes.

Each kernel has a SHA-256 digest of its exact text, and the library joins
every kernel under one header.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy

from .matmul_tiled_source import BARRIER, HEADER
from .matmul_tiled_variants import text_sha256
from .metal_flash_source import MetalFlashError
from .metal_flash_source import require_size as _flash_size
from .metal_fused_source import LOWEST_TEXT

FLOAT32_BYTES = 4
UINT32_BYTES = 4
SIMD_WIDTH = 32
HEADS = 8
SIMD_GROUPS = 8
GROUP_SIZE = SIMD_WIDTH * SIMD_GROUPS
BLOCK_SIZES = (8, 16, 32)
HEAD_DIMS = (64, 128)
CHUNK = 32
PROBE_GROUP = 256

P1 = "p1"
C1 = "c1"
VARIANTS = (P1, C1)
PROBE_EXP = "paged_probe_exp"
GUARDED_K = "if (valid) {"
GUARDED_V = "for (uint t = 0u; t < count; ++t) {"
_NAME = re.compile(r"paged_[a-z0-9_]{1,40}")


class MetalPagedError(MetalFlashError):
    """Raised when a Day 86 kernel, control, launch, check or report is invalid."""


def require_size(value: object, name: str, minimum: int, maximum: int) -> int:
    """Bound an integer as the Metal labs do, and raise this lab's error."""

    try:
        return _flash_size(value, name, minimum, maximum)
    except MetalPagedError:
        raise
    except MetalFlashError as error:
        raise MetalPagedError(str(error)) from error


def scale(head_dim: int) -> float:
    """The float32 value of ``1 / sqrt(head_dim)`` that every side uses."""

    if head_dim not in HEAD_DIMS:
        raise MetalPagedError(f"head_dim must be one of {HEAD_DIMS}")
    return float(numpy.float32(1.0 / numpy.sqrt(float(head_dim))))


def scale_text(head_dim: int) -> str:
    """The shortest decimal text that names the float32 scale exactly."""

    value = numpy.float32(scale(head_dim))
    return numpy.format_float_positional(value, unique=True) + "f"


def lanes_per_token(block: int) -> int:
    """The lanes of a SIMD group that share one token of a block."""

    if block not in BLOCK_SIZES:
        raise MetalPagedError(f"block must be one of {BLOCK_SIZES}")
    return SIMD_WIDTH // block


def kernel_name(variant: str, head_dim: int, block: int | None = None) -> str:
    """Return the kernel of one variant, head dimension and block size."""

    if head_dim not in HEAD_DIMS:
        raise MetalPagedError(f"head_dim must be one of {HEAD_DIMS}")
    if variant == P1:
        lanes_per_token(block)
        return f"paged_p1_b{block}_d{head_dim}"
    if variant == C1 and block is None:
        return f"paged_c1_d{head_dim}"
    raise MetalPagedError(f"{variant!r} with block {block!r} is not a kernel")


def threadgroup_bytes(head_dim: int) -> int:
    """The static threadgroup memory: q, then m, l and acc of the 8 SIMD groups."""

    return FLOAT32_BYTES * (head_dim + 2 * SIMD_GROUPS + SIMD_GROUPS * head_dim)


def _blocks(text: str) -> list[tuple[str, list[str]]]:
    """Pair each line with the block openers around it.

    The generated text puts each opening brace at the end of a line and each
    closing brace at the start of one.
    """

    stack: list[str] = []
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("}"):
            if not stack:
                raise MetalPagedError("a closing brace has no open block")
            stack.pop()
        lines.append((line, list(stack)))
        if line.endswith("{"):
            stack.append(line)
    if stack:
        raise MetalPagedError("a block of the kernel text is not closed")
    return lines


def require_body_barriers(text: str) -> int:
    """Check that every barrier sits at the top level of the kernel body.

    No barrier then depends on a loop bound or a branch, so every thread of
    a group reaches it. Return the count of barriers in the text.
    """

    count = 0
    for line, stack in _blocks(text):
        if line == BARRIER:
            count += 1
            if len(stack) != 1:
                raise MetalPagedError("a barrier sits inside a block of the body")
    return count


def require_guarded_reads(text: str) -> int:
    """Check that every K read is under ``valid`` and every V read under ``count``.

    Return the count of K and V reads in the text.
    """

    count = 0
    for line, stack in _blocks(text):
        if "k[" in line:
            count += 1
            if GUARDED_K not in stack:
                raise MetalPagedError("a read of K is not guarded by valid")
        if "v[" in line:
            count += 1
            if GUARDED_V not in stack:
                raise MetalPagedError("a read of V is not inside the count loop")
    return count


@dataclass(frozen=True)
class PagedKernel:
    """One kernel of the library: its role, buffers, group, memory and text."""

    name: str
    variant: str | None
    head_dim: int | None
    block: int | None
    buffers: tuple[str, ...]
    group_size: int
    threadgroup_bytes: int
    barriers: int
    summary: str
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or _NAME.fullmatch(self.name) is None:
            raise MetalPagedError("a kernel name must be paged_ and a short slug")
        if self.variant is None:
            if self.head_dim is not None or self.name != PROBE_EXP:
                raise MetalPagedError("only the probe has no variant")
        elif self.name != kernel_name(self.variant, self.head_dim, self.block):
            raise MetalPagedError(f"{self.name} must name its variant and shape")
        if (
            type(self.buffers) is not tuple
            or not self.buffers
            or not all(isinstance(name, str) for name in self.buffers)
        ):
            raise MetalPagedError(f"{self.name} must name its buffers")
        require_size(self.group_size, "group_size", SIMD_WIDTH, 1024)
        require_size(self.threadgroup_bytes, "threadgroup_bytes", 0, 32 * 1024)
        if not isinstance(self.summary, str) or not self.summary.isascii():
            raise MetalPagedError(f"{self.name} summary must be ASCII text")
        if f"kernel void {self.name}(" not in self.source:
            raise MetalPagedError(f"{self.name} text does not define the kernel")
        if require_body_barriers(self.source) != self.barriers:
            raise MetalPagedError(f"{self.name} declares the wrong barrier count")
        if self.variant is not None and require_guarded_reads(self.source) != 2:
            raise MetalPagedError(f"{self.name} must read K once and V once")

    @property
    def source_sha256(self) -> str:
        """Hash the exact text of this kernel."""

        return text_sha256(self.source)

    def to_mapping(self) -> dict[str, object]:
        """Return the kernel as a report records it."""

        return {
            "name": self.name,
            "variant": self.variant,
            "head_dim": self.head_dim,
            "block": self.block,
            "buffers": list(self.buffers),
            "group_size": self.group_size,
            "threadgroup_bytes": self.threadgroup_bytes,
            "barriers": self.barriers,
            "summary": self.summary,
            "source_sha256": self.source_sha256,
        }


P1_BUFFERS = ("o", "q", "k", "v", "tables", "table_starts", "lengths")
C1_BUFFERS = ("o", "q", "k", "v", "bases", "lengths")
_THREADS = (
    "uint group [[threadgroup_position_in_grid]]",
    "uint lane [[thread_position_in_threadgroup]]",
    "uint simd_lane [[thread_index_in_simdgroup]]",
    "uint simd_group [[simdgroup_index_in_threadgroup]]",
)


def _value_type(head_dim: int) -> str:
    """Each lane owns ``D / 32`` values of a V row: a float2 or a float4."""

    return f"float{head_dim // SIMD_WIDTH}"


def _kinds(head_dim: int) -> dict[str, str]:
    return {
        "o": "device float*",
        "q": "device const float4*",
        "k": "device const float4*",
        "v": f"device const {_value_type(head_dim)}*",
        "x": "device const float*",
        "y": "device float*",
        "tables": "device const uint*",
        "table_starts": "device const uint*",
        "lengths": "device const uint*",
        "bases": "device const uint*",
    }


def _kernel(comment, name: str, buffers, kinds, threads, body) -> str:
    head = f"kernel void {name}("
    separator = ",\n" + " " * len(head)
    parameters = (
        *(
            f"{kinds[buffer]} {buffer} [[buffer({index})]]"
            for index, buffer in enumerate(buffers)
        ),
        *threads,
    )
    lines = [
        *(f"// {line}" for line in comment),
        *(head + separator.join(parameters) + ") {").splitlines(),
        *(f"    {line}" for line in body),
        "}",
    ]
    return "\n".join(lines) + "\n"


def _decode(variant: str, head_dim: int, block: int) -> str:
    """One decode kernel: P1 with ``block`` tokens, or C1 with chunks of 32."""

    d, g, h = head_dim, SIMD_GROUPS, HEADS
    p = SIMD_WIDTH // block
    quads = d // 4
    width = d // SIMD_WIDTH
    vector = _value_type(d)
    if variant == P1:
        where = [
            "uint first = table_starts[seq];",
        ]
        rows = [
            "uint physical = tables[first + block];",
            f"uint rows = (physical * {h}u + head) * {block}u;",
        ]
        comment = [
            f"P1: paged decode, blocks of {block} tokens, head dim {d}. One group",
            "takes one sequence and head; SIMD group g takes the blocks g, g + 8",
            f"and so on, read through the block table; {p} lane(s) share a token.",
        ]
    else:
        where = ["uint base = bases[group];"]
        rows = [f"uint rows = base + block * {block}u;"]
        comment = [
            f"C1: contiguous decode, chunks of {block} tokens, head dim {d}. The",
            "same steps as P1 at 32 tokens, with an address in place of the",
            "block table read.",
        ]
    shuffles = [
        f"    dot += simd_shuffle_xor(dot, {step}u);" for step in (1, 2) if step < p
    ]
    body = [
        f"threadgroup float4 q_row[{quads}];",
        f"threadgroup float part_m[{g}];",
        f"threadgroup float part_l[{g}];",
        f"threadgroup float part_acc[{g * d}];",
        f"uint seq = group / {h}u;",
        f"uint head = group % {h}u;",
        "uint length = lengths[seq];",
        *where,
        f"uint blocks = (length + {block - 1}u) / {block}u;",
        f"if (lane < {quads}u) {{",
        f"    q_row[lane] = q[group * {quads}u + lane];",
        "}",
        BARRIER,
        f"uint slot = simd_lane / {p}u;",
        f"uint part = simd_lane % {p}u;",
        f"float m = {LOWEST_TEXT};",
        "float l = 0.0f;",
        f"{vector} acc = {vector}(0.0f);",
        f"for (uint block = simd_group; block < blocks; block += {g}u) {{",
        *(f"    {line}" for line in rows),
        f"    uint token = block * {block}u + slot;",
        "    bool valid = token < length;",
        "    float dot = 0.0f;",
        f"    {GUARDED_K}",
        f"        for (uint i = 0u; i < {quads // p}u; ++i) {{",
        f"            float4 qq = q_row[part + {p}u * i];",
        f"            float4 kk = k[(rows + slot) * {quads}u + part + {p}u * i];",
        "            dot = fma(qq.x, kk.x, dot);",
        "            dot = fma(qq.y, kk.y, dot);",
        "            dot = fma(qq.z, kk.z, dot);",
        "            dot = fma(qq.w, kk.w, dot);",
        "        }",
        "    }",
        *shuffles,
        f"    float s = dot * {scale_text(d)};",
        f"    float top = simd_max(valid ? s : {LOWEST_TEXT});",
        "    float next = max(m, top);",
        "    float alpha = precise::exp(m - next);",
        "    float w = valid ? precise::exp(s - next) : 0.0f;",
        "    l = l * alpha + simd_sum(part == 0u ? w : 0.0f);",
        "    acc *= alpha;",
        f"    uint count = min({block}u, length - block * {block}u);",
        f"    {GUARDED_V}",
        f"        float weight = simd_shuffle(w, ushort(t * {p}u));",
        f"        acc = fma({vector}(weight), v[(rows + t) * {SIMD_WIDTH}u + simd_lane], "
        "acc);",
        "    }",
        "    m = next;",
        "}",
        "if (simd_lane == 0u) {",
        "    part_m[simd_group] = m;",
        "    part_l[simd_group] = l;",
        "}",
        *(
            f"part_acc[simd_group * {d}u + {width}u * simd_lane + {c}u] = "
            f"acc.{'xyzw'[c]};"
            for c in range(width)
        ),
        BARRIER,
        f"if (lane < {d}u) {{",
        "    float top = part_m[0];",
        f"    for (uint j = 1u; j < {g}u; ++j) {{",
        "        top = max(top, part_m[j]);",
        "    }",
        "    float total = 0.0f;",
        "    float out = 0.0f;",
        f"    for (uint j = 0u; j < {g}u; ++j) {{",
        "        float f = precise::exp(part_m[j] - top);",
        "        total = fma(part_l[j], f, total);",
        f"        out = fma(part_acc[j * {d}u + lane], f, out);",
        "    }",
        f"    o[group * {d}u + lane] = precise::divide(out, total);",
        "}",
    ]
    buffers = P1_BUFFERS if variant == P1 else C1_BUFFERS
    return _kernel(
        comment,
        kernel_name(variant, d, block if variant == P1 else None),
        buffers,
        _kinds(d),
        _THREADS,
        body,
    )


_PROBE = _kernel(
    [
        "Probe: y = precise::exp(x), one thread per argument, so a run can",
        "measure the exp error that the bound assumes.",
    ],
    PROBE_EXP,
    ("y", "x"),
    _kinds(HEAD_DIMS[0]),
    ("uint i [[thread_position_in_grid]]",),
    ["y[i] = precise::exp(x[i]);"],
)


def _registry() -> dict[str, PagedKernel]:
    kernels = []
    for head_dim in HEAD_DIMS:
        for block in BLOCK_SIZES:
            kernels.append(
                PagedKernel(
                    kernel_name(P1, head_dim, block),
                    P1,
                    head_dim,
                    block,
                    P1_BUFFERS,
                    GROUP_SIZE,
                    threadgroup_bytes(head_dim),
                    2,
                    f"one sequence and head per group; K and V through the block "
                    f"table in blocks of {block}; online softmax in each SIMD "
                    "group, then one merge",
                    _decode(P1, head_dim, block),
                )
            )
        kernels.append(
            PagedKernel(
                kernel_name(C1, head_dim),
                C1,
                head_dim,
                None,
                C1_BUFFERS,
                GROUP_SIZE,
                threadgroup_bytes(head_dim),
                2,
                "one sequence and head per group; K and V in one run of rows, "
                "chunks of 32; online softmax in each SIMD group, then one merge",
                _decode(C1, head_dim, CHUNK),
            )
        )
    kernels.append(
        PagedKernel(
            PROBE_EXP,
            None,
            None,
            None,
            ("y", "x"),
            PROBE_GROUP,
            0,
            0,
            "precise::exp at each argument",
            _PROBE,
        )
    )
    return {kernel.name: kernel for kernel in kernels}


KERNELS = _registry()


def paged_library() -> str:
    """Join the header and every kernel into the one text that compiles."""

    return HEADER + "".join("\n" + kernel.source for kernel in KERNELS.values())


def library_sha256() -> str:
    """Hash the exact library text that ``compile_shader`` receives."""

    return text_sha256(paged_library())
