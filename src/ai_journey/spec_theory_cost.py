"""A cost model of speculative decoding on declared A100 and H100 inputs.

Everything here is a model. No GPU, draft model or vLLM server ran, and
nothing was timed. The model reads two earlier configs, by file name and
pinned digest, through their own loaders, as the Day 87 disaggregation
model does:

* the Day 61 plan: a 7B-class target decoder with 32 layers, 32 query heads,
  8 KV heads, head size 128, 2-byte values and an 80 GiB device budget. It is
  a lab plan, not a published checkpoint. Its speculative section declares
  k = 4 draft tokens and alpha = 4/5;
* the Day 82 declared A100 and H100 inputs: the dense peak C of the math path
  and the memory bandwidth B of each GPU.

The draft decoder is a lab choice of this config: a 1B-class shape with 2-byte
values, not a published checkpoint.

One step of a decoder over ``rows`` query tokens of ``seqs`` sequences at
context ``ctx`` takes the Day 87 decode-step time, from the Day 61 helpers:

    F = 2 N rows + 4 L rows H d ctx,   M = N w + seqs ctx b,
    t = max(F / C, M / B).

For a batch of D sequences, a decode step has rows = seqs = D. A verify step
checks k + 1 tokens of each sequence, so rows = D (k + 1). It reads the
weights and the KV cache once (Section 3.4), so M stays the same. With t_d
for the decode step, t_q for one draft step and t_v for the verify step:

    c = t_q / t_d,   v = t_v / t_d,   gain = E(k, alpha) / (k c + v).

Theorem 3.8 is the case v = 1: the assumption of Section 3.3 that a target
run on k + 1 tokens takes the time of a run on one token. While the verify
step stays memory-bound, v stays near 1. Once the verify step turns
compute-bound, v grows toward k + 1, and the gain falls. A draft that is
slower than the target gives c > 1, and then no k pays.

v >= 1 always, so gain(k) < 1 / ((1 - alpha)(k c + 1)), and the best-k search
of ``spec_theory_acceptance`` stops in the same way. A k counts only when
a sequence of ctx + k + 1 tokens fits the context of the Day 61 plan. The
Day 61 admission rule and the Day 87 model use the same limit. The target
and draft KV of D such sequences must also fit the Day 61 KV budget less the
draft weights. A grid context ctx must leave room for the new token of a
decode step, so ``build_inputs`` refuses a ctx + 1 above the plan context.

Each choice of one alpha gets one verdict: ``speculate`` when the best k that
fits pays, ``decode`` when a k fits but no k that fits pays, and
``does-not-fit`` when no k fits. The Day 61 plan point uses the same rule for
its one k. Thus a stop for KV room or context never counts as a stop of the
gain, and ``baseline_fits`` tells whether plain decoding still fits.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .inference_capacity import DeviceMemoryBudget
from .inference_kv import InferenceCapacityError, KVCacheLayout
from .inference_protocol import InferenceProtocol
from .inference_work import estimate_decode_memory_traffic, estimate_decode_step_work
from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .matmul_model_traffic import ratio_mapping
from .prefix_cache_blocks import PrefixCacheError
from .prefix_cache_disagg import model_plan
from .spec_theory_acceptance import MAX_SEARCH, tokens_per_step, walltime_gain
from .spec_theory_config import (
    REFERENCE_ROLES,
    CostSpec,
    DraftModel,
    SpecTheoryError,
    require,
)
from .triton_tc_config import Device, TcModelConfig
from .triton_tc_config import parse_config as parse_device_config
from .triton_tc_kernel import TritonTcError

GIGA = 10**9
TERA = 10**12
MAX_REFERENCE_BYTES = 64 * 1024
VERDICTS = ("speculate", "decode", "does-not-fit")
RULE = (
    "t = max(F / C, M / B) with F = 2 N rows + 4 L rows H d ctx and "
    "M = N w + seqs ctx b, from inference_work.estimate_decode_step_work and "
    "estimate_decode_memory_traffic, as the Day 87 decode step; decode: rows = "
    "seqs = D for a batch of D; verify of k + 1 tokens: rows = D (k + 1), "
    "seqs = D; draft step: the draft shape with rows = seqs = D; c = t_draft / "
    "t_decode; v = "
    "t_verify / t_decode; gain = E(k, alpha) / (k c + v), and Theorem 3.8 is "
    "v = 1; a k counts only when ctx + k + 1 tokens fit the context of the "
    "Day 61 plan and D (ctx + k + 1) (b_target + b_draft) KV bytes fit the "
    "Day 61 KV budget less the draft weight bytes; each grid ctx needs ctx + 1 "
    "tokens in that context; verdict for each alpha and for the Day 61 plan k: "
    "speculate when the best k that fits has gain > 1, decode when a k fits but "
    "none pays, does-not-fit when no k fits"
)
OMITTED = (
    "kernel launch overhead, which a small draft model pays at every step",
    "the KV writes of the new tokens, and the rollback of rejected tokens",
    "the extra keys of the verified tokens: each one attends ctx keys",
    "the sampling and rejection work itself",
    "acceptance that differs between the sequences of one batch",
    "tensor parallelism, CUDA graphs, quantization and the vLLM scheduler",
)


def read_references(spec: CostSpec, base: Path) -> dict[str, dict]:
    """Read the referenced configs in ``base`` and check each pinned digest."""

    require(type(spec) is CostSpec, "spec must be CostSpec")
    require(isinstance(base, Path), "base must be pathlib.Path")
    references: dict[str, dict] = {}
    for reference in spec.references:
        try:
            payload = read_bounded(
                base / reference.file, limit=MAX_REFERENCE_BYTES, label=reference.file
            )
            content = loads_strict(payload, label=reference.file)
        except KernelLaunchError as error:
            raise SpecTheoryError(str(error)) from error
        digest = canonical_sha256(content)
        require(
            digest == reference.sha256,
            f"{reference.file} changed: its canonical SHA-256 is {digest}, "
            f"not the pinned {reference.sha256}",
        )
        references[reference.role] = {
            "file": reference.file,
            "sha256": digest,
            "content": content,
        }
    return references


@dataclass(frozen=True)
class CostInputs:
    """The parsed earlier configs and the grid of the cost model."""

    spec: CostSpec
    plan: InferenceProtocol
    devices: TcModelConfig


def build_inputs(spec: CostSpec, references: Mapping) -> CostInputs:
    """Parse the referenced configs with their own loaders."""

    require(type(spec) is CostSpec, "spec must be CostSpec")
    require(
        isinstance(references, Mapping) and set(references) == set(REFERENCE_ROLES),
        f"references must hold {REFERENCE_ROLES}",
    )
    for role in REFERENCE_ROLES:
        pinned = spec.reference(role)
        item = references[role]
        require(
            isinstance(item, Mapping)
            and set(item) == {"file", "sha256", "content"}
            and item["file"] == pinned.file
            and item["sha256"] == pinned.sha256
            and canonical_sha256(item["content"]) == pinned.sha256,
            f"the {role} reference does not match its pinned file and digest",
        )
    try:
        plan = model_plan(references["model_plan"]["content"])
    except PrefixCacheError as error:
        raise SpecTheoryError(str(error)) from error
    try:
        devices = parse_device_config(references["devices"]["content"])
    except (TritonTcError, TypeError) as error:
        raise SpecTheoryError(f"invalid device config: {error}") from error
    require(plan.bytes_per_element == 2, "the model plan must store 2-byte values")
    longest = spec.context_tokens[-1]
    require(
        longest + 1 <= plan.context_tokens,
        f"a decode step at a context of {longest} tokens holds {longest + 1} "
        f"tokens, more than the {plan.context_tokens}-token context of the "
        "model plan",
    )
    try:
        DeviceMemoryBudget(
            plan.total_device_bytes,
            plan.model_bytes + spec.draft.parameter_count * plan.bytes_per_element,
            plan.runtime_reserve_bytes,
        )
    except InferenceCapacityError as error:
        raise SpecTheoryError(f"the draft weights leave no KV room: {error}") from error
    return CostInputs(spec, plan, devices)


def load_inputs(spec: CostSpec, base: Path) -> tuple[CostInputs, dict]:
    """Read and check the referenced configs; return the inputs and the references."""

    references = read_references(spec, base)
    return build_inputs(spec, references), references


@dataclass(frozen=True)
class Shape:
    """The parts of a decoder that the step model needs."""

    parameter_count: int
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int
    bytes_per_element: int

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * self.bytes_per_element

    @property
    def weight_bytes(self) -> int:
        return self.parameter_count * self.bytes_per_element


def target_shape(plan: InferenceProtocol) -> Shape:
    return Shape(
        plan.parameter_count,
        plan.layers,
        plan.query_heads,
        plan.kv_heads,
        plan.head_dim,
        plan.bytes_per_element,
    )


def draft_shape(draft: DraftModel, bytes_per_element: int) -> Shape:
    return Shape(
        draft.parameter_count,
        draft.layers,
        draft.query_heads,
        draft.kv_heads,
        draft.head_dim,
        bytes_per_element,
    )


@dataclass(frozen=True)
class StepTime:
    """The compute and memory times of one step; the step takes the larger."""

    compute_seconds: Fraction
    memory_seconds: Fraction

    @property
    def seconds(self) -> Fraction:
        return max(self.compute_seconds, self.memory_seconds)

    @property
    def bound(self) -> str:
        return "compute" if self.compute_seconds >= self.memory_seconds else "memory"


def step_time(
    shape: Shape,
    *,
    context: int,
    sequences: int,
    tokens: int,
    peak: Fraction,
    bandwidth: Fraction,
) -> StepTime:
    """One step of ``tokens`` query tokens in each of ``sequences`` sequences."""

    try:
        work = estimate_decode_step_work(
            parameter_count=shape.parameter_count,
            layers=shape.layers,
            query_heads=shape.query_heads,
            head_dim=shape.head_dim,
            context_tokens=context,
            batch_size=sequences * tokens,
        )
        traffic = estimate_decode_memory_traffic(
            parameter_count=shape.parameter_count,
            weight_bytes_per_parameter=shape.bytes_per_element,
            cache=KVCacheLayout(
                shape.layers,
                shape.kv_heads,
                shape.head_dim,
                context,
                sequences,
                shape.bytes_per_element,
            ),
        )
    except (InferenceCapacityError, TypeError) as error:
        raise SpecTheoryError(f"step model: {error}") from error
    return StepTime(
        Fraction(work.total_flops) / peak, Fraction(traffic.total_bytes) / bandwidth
    )


def _ms(value: Fraction) -> dict[str, object]:
    return ratio_mapping(value * 1000)


@dataclass(frozen=True)
class Choice:
    """The best k of one row and one alpha, or k = 0 when none pays or fits."""

    alpha: Fraction
    draft_tokens: int
    gain: Fraction
    verify: StepTime | None
    theorem_gain: Fraction | None
    fits: bool
    verdict: str

    def to_mapping(self, decode: Fraction) -> dict[str, object]:
        verify = self.verify
        return {
            "alpha": ratio_mapping(self.alpha),
            "best_draft_tokens": self.draft_tokens,
            "gain": ratio_mapping(self.gain),
            "verify_ms": None if verify is None else _ms(verify.seconds),
            "verify_bound": None if verify is None else verify.bound,
            "verify_ratio": None
            if verify is None
            else ratio_mapping(verify.seconds / decode),
            "theorem_3_8_gain": None
            if self.theorem_gain is None
            else ratio_mapping(self.theorem_gain),
            "speculation_fits": self.fits,
            "verdict": self.verdict,
        }


@dataclass(frozen=True)
class CostRow:
    """One GPU, context and batch size: the steps and the choice of each alpha."""

    device: str
    context_tokens: int
    batch_size: int
    decode: StepTime
    draft: StepTime
    baseline_fits: bool
    choices: tuple[Choice, ...]
    plan: Choice

    @property
    def cost_ratio(self) -> Fraction:
        return self.draft.seconds / self.decode.seconds

    def choice(self, alpha: Fraction) -> Choice:
        for item in self.choices:
            if item.alpha == alpha:
                return item
        raise SpecTheoryError(f"the row has no alpha {alpha}")

    def to_mapping(self) -> dict[str, object]:
        decode = self.decode.seconds
        return {
            "device": self.device,
            "context_tokens": self.context_tokens,
            "batch_size": self.batch_size,
            "decode_ms": _ms(decode),
            "decode_bound": self.decode.bound,
            "draft_ms": _ms(self.draft.seconds),
            "draft_bound": self.draft.bound,
            "draft_cost_ratio": ratio_mapping(self.cost_ratio),
            "baseline_fits": self.baseline_fits,
            "choices": [item.to_mapping(decode) for item in self.choices],
            "plan_point": self.plan.to_mapping(decode),
        }


def _fits(
    tokens: int, sequences: int, per_token: int, capacity: int, context_limit: int
) -> bool:
    """Sequences of ``tokens`` tokens fit the plan context and the KV bytes."""

    return tokens <= context_limit and sequences * tokens * per_token <= capacity


def _evaluate(
    k: int,
    alpha: Fraction,
    decode: StepTime,
    draft: StepTime,
    verify: StepTime,
) -> tuple[Fraction, Fraction]:
    cost = draft.seconds / decode.seconds
    ratio = verify.seconds / decode.seconds
    gain = tokens_per_step(k, alpha) / (k * cost + ratio)
    return gain, walltime_gain(k, alpha, cost)


def cost_rows(inputs: CostInputs) -> tuple[CostRow, ...]:
    """Apply the step model of the module docstring to every cell of the grid."""

    require(type(inputs) is CostInputs, "inputs must be CostInputs")
    spec, plan = inputs.spec, inputs.plan
    target = target_shape(plan)
    small = draft_shape(spec.draft, plan.bytes_per_element)
    capacity = plan.device_budget.kv_bytes
    spec_capacity = capacity - small.weight_bytes
    per_token = target.kv_bytes_per_token + small.kv_bytes_per_token
    context_limit = plan.context_tokens
    planned = plan.speculative
    rows = []
    for device in inputs.devices.devices:
        peak = device.path(spec.math_path).dense_tflops * TERA
        bandwidth = device.bandwidth_gbps * GIGA
        limits = {"peak": peak, "bandwidth": bandwidth}
        for context in spec.context_tokens:
            for size in spec.batch_sizes:
                decode = step_time(
                    target, context=context, sequences=size, tokens=1, **limits
                )
                draft = step_time(
                    small, context=context, sequences=size, tokens=1, **limits
                )
                baseline = _fits(
                    context + 1,
                    size,
                    target.kv_bytes_per_token,
                    capacity,
                    context_limit,
                )
                choices = []
                for alpha in spec.alphas:
                    choices.append(
                        _choose(
                            alpha,
                            decode,
                            draft,
                            target,
                            baseline,
                            limits,
                            context,
                            size,
                            per_token,
                            spec_capacity,
                            context_limit,
                        )
                    )
                k = planned.draft_tokens
                rate = planned.acceptance_probability
                verify = step_time(
                    target, context=context, sequences=size, tokens=k + 1, **limits
                )
                gain, theorem = _evaluate(k, rate, decode, draft, verify)
                fits = _fits(
                    context + k + 1, size, per_token, spec_capacity, context_limit
                )
                verdict = (
                    "does-not-fit"
                    if not (baseline and fits)
                    else "speculate"
                    if gain > 1
                    else "decode"
                )
                plan_point = Choice(rate, k, gain, verify, theorem, fits, verdict)
                rows.append(
                    CostRow(
                        device=device.key,
                        context_tokens=context,
                        batch_size=size,
                        decode=decode,
                        draft=draft,
                        baseline_fits=baseline,
                        choices=tuple(choices),
                        plan=plan_point,
                    )
                )
    return tuple(rows)


def _choose(
    alpha: Fraction,
    decode: StepTime,
    draft: StepTime,
    target: Shape,
    baseline: bool,
    limits: Mapping[str, Fraction],
    context: int,
    size: int,
    per_token: int,
    capacity: int,
    context_limit: int,
) -> Choice:
    """Search k = 1, 2, ... for the best gain among the k that fit."""

    if not baseline:
        return Choice(alpha, 0, Fraction(1), None, None, False, "does-not-fit")
    cost = draft.seconds / decode.seconds
    best: Choice | None = None
    best_gain = Fraction(1)
    k = 0
    while True:
        bound = 1 / ((1 - alpha) * ((k + 1) * cost + 1))
        if bound <= best_gain:
            break
        k += 1
        require(k <= MAX_SEARCH, "the best k search passed its cap")
        if not _fits(context + k + 1, size, per_token, capacity, context_limit):
            break
        verify = step_time(
            target, context=context, sequences=size, tokens=k + 1, **limits
        )
        gain, theorem = _evaluate(k, alpha, decode, draft, verify)
        if gain > best_gain:
            best_gain = gain
            best = Choice(alpha, k, gain, verify, theorem, True, "speculate")
    if best is not None:
        return best
    # k = 1 needs the least room, so no k fits when k = 1 does not fit.
    fits = _fits(context + 2, size, per_token, capacity, context_limit)
    verdict = "decode" if fits else "does-not-fit"
    return Choice(alpha, 0, Fraction(1), None, None, fits, verdict)


def device_mapping(device: Device, math_path: str) -> dict[str, object]:
    peak = device.path(math_path).dense_tflops
    bandwidth = device.bandwidth_gbps
    return {
        "device": device.key,
        "device_name": device.name,
        "target": device.target,
        "math_path": math_path,
        "peak_tflops": ratio_mapping(peak),
        "memory_gb_per_second": ratio_mapping(bandwidth),
        "ridge_flops_per_byte": ratio_mapping(peak * 1000 / bandwidth),
    }


def inputs_mapping(inputs: CostInputs) -> dict[str, object]:
    """Return the values that the step model uses, each traced to its config."""

    require(type(inputs) is CostInputs, "inputs must be CostInputs")
    plan = inputs.plan
    target = target_shape(plan)
    small = draft_shape(inputs.spec.draft, plan.bytes_per_element)
    return {
        "model_plan": {
            "name": plan.name,
            "parameter_count": plan.parameter_count,
            "layers": plan.layers,
            "query_heads": plan.query_heads,
            "kv_heads": plan.kv_heads,
            "head_dim": plan.head_dim,
            "bytes_per_element": plan.bytes_per_element,
            "context_tokens": plan.context_tokens,
            "weight_bytes": target.weight_bytes,
            "kv_bytes_per_token": target.kv_bytes_per_token,
            "kv_budget_bytes": plan.device_budget.kv_bytes,
            "speculative_draft_tokens": plan.speculative.draft_tokens,
            "speculative_alpha": ratio_mapping(plan.speculative.acceptance_probability),
        },
        "draft": {
            **inputs.spec.draft.to_mapping(),
            "bytes_per_element": plan.bytes_per_element,
            "weight_bytes": small.weight_bytes,
            "kv_bytes_per_token": small.kv_bytes_per_token,
        },
        "devices": [
            device_mapping(device, inputs.spec.math_path)
            for device in inputs.devices.devices
        ],
    }


def summary_mapping(rows: tuple[CostRow, ...], spec: CostSpec) -> list[dict]:
    """For each GPU, context and alpha: where speculation pays and where it stops."""

    result = []
    devices = []
    for row in rows:
        if row.device not in devices:
            devices.append(row.device)
    for device in devices:
        for context in spec.context_tokens:
            mine = [
                row
                for row in rows
                if row.device == device and row.context_tokens == context
            ]
            compute = [row.batch_size for row in mine if row.decode.bound == "compute"]
            unfit = [row.batch_size for row in mine if not row.baseline_fits]
            for alpha in spec.alphas:
                verdicts = [(row.batch_size, row.choice(alpha).verdict) for row in mine]
                paying = [size for size, verdict in verdicts if verdict == "speculate"]
                stops = [size for size, verdict in verdicts if verdict == "decode"]
                result.append(
                    {
                        "device": device,
                        "context_tokens": context,
                        "alpha": ratio_mapping(alpha),
                        "largest_paying_batch": max(paying) if paying else None,
                        "first_batch_where_it_stops": min(stops) if stops else None,
                        "first_compute_bound_decode_batch": min(compute)
                        if compute
                        else None,
                        "first_batch_that_does_not_fit": min(unfit) if unfit else None,
                    }
                )
    return result


def cost_mapping(spec: CostSpec, references: Mapping) -> dict[str, object]:
    """Return the inputs, every row of the grid and the summary of the model."""

    inputs = build_inputs(spec, references)
    rows = cost_rows(inputs)
    return {
        "model": True,
        "measured": False,
        "rule": RULE,
        "omitted": list(OMITTED),
        "inputs": inputs_mapping(inputs),
        "rows": [row.to_mapping() for row in rows],
        "summary": summary_mapping(rows, spec),
    }
