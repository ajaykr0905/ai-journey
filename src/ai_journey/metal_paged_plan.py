"""The declared Day 86 plan: five comparisons, each with its hypothesis.

This module fixes the plan before any timing of the lab. A timing point
runs five sides on the same logical rows: P1 at blocks of 8, 16 and 32
tokens over three shuffled pools, C1 over the contiguous cache, and
``torch.nn.functional.scaled_dot_product_attention`` on the MPS device over
the same contiguous cache. Each step of the plan names a first side, a base
side, the batch sizes where it applies, the one change between the sides, a
hypothesis and the verdicts that it predicts. A report seals the digest of
this plan with the digest of every kernel text, and a config must name that
digest, so a hypothesis cannot move after its run.

A prediction uses the verdicts of the Day 76 ratio rule: ``faster``,
``slower`` and ``no_clear_difference``, for the first side over its base at
one point of one run.

``DECLARED`` holds the numbers of the PagedAttention paper that the plan
names. Each one is a declared input with its source, not a measurement of
this host, and the paper measured NVIDIA GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .matmul_tiled_comparison import NO_CLEAR_DIFFERENCE, SLOWER, VERDICTS
from .memory_access_plan import canonical_json_bytes
from .metal_paged_source import (
    BLOCK_SIZES,
    C1,
    HEAD_DIMS,
    KERNELS,
    P1,
    MetalPagedError,
    kernel_name,
)

P1_B8 = "p1_b8"
P1_B16 = "p1_b16"
P1_B32 = "p1_b32"
C1_SIDE = "c1"
TORCH_SDPA = "torch_sdpa"
PAGED_SIDES = (P1_B8, P1_B16, P1_B32)
KERNEL_SIDES = (*PAGED_SIDES, C1_SIDE)
SIDES = (*KERNEL_SIDES, TORCH_SDPA)
BATCHES = (1, 8, 32)
TORCH_CALL = (
    "torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=s) on views "
    "of the device rows: q of shape B x 8 x 1 x D, and k and v of shape B x 8 x "
    "L x D over the contiguous cache, with s the float32 scale of the head "
    "dimension, on the MPS device"
)
PAPER = (
    "W. Kwon and others, Efficient Memory Management for Large Language Model "
    "Serving with PagedAttention, SOSP 2023"
)
DECLARED = (
    {
        "quantity": (
            "attention kernel latency of the paged kernel of vLLM over the "
            "FasterTransformer kernel, on NVIDIA GPUs"
        ),
        "value": "20 to 26 percent higher",
        "source": f"{PAPER}, section 7.1, kernel microbenchmark",
        "status": "declared",
    },
    {
        "quantity": "the default block size of vLLM",
        "value": "16 tokens",
        "source": f"{PAPER}, section 7.2, impact of block size",
        "status": "declared",
    },
    {
        "quantity": (
            "share of the KV cache memory that holds token states in the "
            "earlier systems of the paper"
        ),
        "value": "20.4 to 38.2 percent",
        "source": f"{PAPER}, section 1 and figure 2",
        "status": "declared",
    },
)
MAX_TEXT = 700


def side_kernel(side: str, head_dim: int) -> str:
    """The kernel that one kernel side launches at one head dimension."""

    if side == C1_SIDE:
        return kernel_name(C1, head_dim)
    if side in PAGED_SIDES:
        return kernel_name(P1, head_dim, side_block(side))
    raise MetalPagedError(f"{side!r} is not a kernel side")


def side_block(side: str) -> int:
    """The block size of one paged side."""

    if side not in PAGED_SIDES:
        raise MetalPagedError(f"{side!r} is not a paged side")
    return BLOCK_SIZES[PAGED_SIDES.index(side)]


@dataclass(frozen=True)
class PagedStep:
    """One comparison: a first side over a base side, with its hypothesis."""

    step: str
    first: str
    base: str
    batches: tuple[int, ...]
    change: str
    hypothesis: str
    predicted: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.step, str) or not self.step.isascii():
            raise MetalPagedError("a step needs an ASCII name")
        if self.first not in SIDES or self.base not in SIDES or self.first == self.base:
            raise MetalPagedError(f"{self.step} must compare two distinct sides")
        if (
            type(self.batches) is not tuple
            or not self.batches
            or len(set(self.batches)) != len(self.batches)
            or not set(self.batches) <= set(BATCHES)
        ):
            raise MetalPagedError(f"{self.step} must name batch sizes of {BATCHES}")
        for text, label in ((self.change, "change"), (self.hypothesis, "hypothesis")):
            if (
                not isinstance(text, str)
                or not text.isascii()
                or not 1 <= len(text) <= MAX_TEXT
            ):
                raise MetalPagedError(
                    f"{self.step} {label} must be ASCII text of 1 to {MAX_TEXT} "
                    "characters"
                )
        if (
            type(self.predicted) is not tuple
            or not self.predicted
            or len(set(self.predicted)) != len(self.predicted)
            or not set(self.predicted) <= set(VERDICTS)
        ):
            raise MetalPagedError(
                f"{self.step} must predict distinct verdicts from {', '.join(VERDICTS)}"
            )

    def applies(self, batch: int) -> bool:
        """Whether the step predicts a verdict at a point of this batch size."""

        return batch in self.batches

    def to_mapping(self) -> dict[str, object]:
        """Return the step as a report seals it."""

        return {
            "step": self.step,
            "first": self.first,
            "base": self.base,
            "batches": list(self.batches),
            "change": self.change,
            "hypothesis": self.hypothesis,
            "predicted": list(self.predicted),
        }


PLAN = (
    PagedStep(
        step="p1_b32_over_c1",
        first=P1_B32,
        base=C1_SIDE,
        batches=BATCHES,
        change=(
            "Read K and V through the block table, in blocks of 32 tokens that "
            "sit in a shuffled order in the pool. Every other operation of C1 "
            "stays the same, in the same order."
        ),
        hypothesis=(
            "P1 adds one dependent read of a 4-byte table entry for each block of "
            "32 tokens, beside 2 * 32 * D * 4 bytes of K and V, and each block is "
            "one run of 32 rows. P1 at 32 tokens is within the 1.1 rule of C1 at "
            "every point."
        ),
        predicted=(NO_CLEAR_DIFFERENCE,),
    ),
    PagedStep(
        step="p1_b16_over_c1",
        first=P1_B16,
        base=C1_SIDE,
        batches=BATCHES,
        change=(
            "Use blocks of 16 tokens, the declared default block size of vLLM. "
            "Two lanes share each token, one shuffle adds the two halves of each "
            "score, and each SIMD group takes twice the steps of C1."
        ),
        hypothesis=(
            "The paper declares 20 to 26 percent higher attention kernel latency "
            "for its paged kernel than for FasterTransformer on NVIDIA GPUs; that "
            "number is an input, not a result of this host. Here the bytes stay "
            "the same and the steps double, so P1 at 16 tokens is not faster than "
            "C1 at any point."
        ),
        predicted=(NO_CLEAR_DIFFERENCE, SLOWER),
    ),
    PagedStep(
        step="p1_b8_over_p1_b32_at_batch_1",
        first=P1_B8,
        base=P1_B32,
        batches=(1,),
        change=(
            "Use blocks of 8 tokens. Four lanes share each token, two shuffles "
            "add the parts of each score, and each SIMD group takes four times "
            "the steps of P1 at 32 tokens."
        ),
        hypothesis=(
            "At batch 1 only 8 groups run, one for each head, so the GPU cannot "
            "hide the latency of each step. Four times the steps make P1 at 8 "
            "tokens slower than P1 at 32 tokens by 1.1 or more at every point "
            "of batch 1."
        ),
        predicted=(SLOWER,),
    ),
    PagedStep(
        step="p1_b8_over_p1_b32_at_batch_32",
        first=P1_B8,
        base=P1_B32,
        batches=(32,),
        change=(
            "Use blocks of 8 tokens at batch 32, the same change as the step "
            "before at the largest batch."
        ),
        hypothesis=(
            "At batch 32, 256 groups run, and the K and V bytes set the time. "
            "The bytes do not change, so P1 at 8 tokens is within the 1.1 rule "
            "of P1 at 32 tokens at every point of batch 32."
        ),
        predicted=(NO_CLEAR_DIFFERENCE,),
    ),
    PagedStep(
        step="c1_over_torch",
        first=C1_SIDE,
        base=TORCH_SDPA,
        batches=BATCHES,
        change=(
            "Compare the contiguous kernel with the PyTorch call on the same "
            "contiguous cache."
        ),
        hypothesis=(
            "C1 uses scalar fma and one group for each sequence and head, and it "
            "does not split a long context across groups. C1 is slower than the "
            "PyTorch call at every point."
        ),
        predicted=(SLOWER,),
    ),
)


def require_plan(steps: object) -> tuple[PagedStep, ...]:
    """Check the plan as a whole: steps with distinct names."""

    if type(steps) is not tuple or not steps:
        raise MetalPagedError("a plan is a tuple of steps")
    if not all(isinstance(step, PagedStep) for step in steps):
        raise TypeError("a plan holds PagedStep values")
    if len({step.step for step in steps}) != len(steps):
        raise MetalPagedError("each step of the plan needs its own name")
    return steps


def kernel_digests() -> dict[str, str]:
    """The digest of every kernel text that a side of the plan launches."""

    return {
        side_kernel(side, head_dim): KERNELS[side_kernel(side, head_dim)].source_sha256
        for head_dim in HEAD_DIMS
        for side in KERNEL_SIDES
    }


def plan_mapping(steps: tuple[PagedStep, ...] = PLAN) -> dict[str, object]:
    """Return the plan as a report seals it, with the kernel digests."""

    require_plan(steps)
    return {
        "sides": list(SIDES),
        "torch_call": TORCH_CALL,
        "declared": [dict(entry) for entry in DECLARED],
        "kernels": kernel_digests(),
        "steps": [step.to_mapping() for step in steps],
    }


def plan_sha256(steps: tuple[PagedStep, ...] = PLAN) -> str:
    """Bind the whole plan, every hypothesis and kernel digest, to one digest."""

    return sha256(canonical_json_bytes(plan_mapping(steps))).hexdigest()


require_plan(PLAN)
