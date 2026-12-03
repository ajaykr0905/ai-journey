"""A model of disaggregated prefill and decode on declared A100 and H100 inputs.

Everything here is a model. No GPU, NVLink, InfiniBand link or vLLM server
ran, and nothing was timed. The model reads three earlier configs, by file
name and pinned digest, through their own loaders:

* the Day 61 plan: a 7B-class decoder that the Day 61 lab chose, with 32
  layers, 32 query heads, 8 KV heads, head size 128, 2-byte values and an
  80 GiB device budget. It is a lab plan, not a published checkpoint;
* the Day 82 declared A100 and H100 inputs: the dense peak of the math path
  and the memory bandwidth of each GPU;
* the Day 83 declared NVLink and InfiniBand inputs: the NVLink rate of one
  GPU in one direction, the rate of one InfiniBand port, and the step
  latency of each link, which this model takes as the fixed cost of a move.

For prompt length P, output length O and D decode streams, with N
parameters, L layers, H query heads, head size d, W weight bytes, b KV bytes
per token, peak compute C and memory bandwidth B, in exact fractions:

* prefill: F_p = 2 N P + 4 L H d P^2 and t_p = max(F_p / C, W / B);
* one decode step at the mid-output context c = P + O // 2:
  F_d = 2 N D + 4 L D H d c, M_d = W + D c b and t_d = max(F_d / C, M_d / B);
* in steady state D / O new prompts join per step. A colocated GPU mixes
  their prefill work into its decode steps, as ideal chunked prefill does:
  t_c = max((F_d + (D / O) F_p) / C, M_d / B);
* a disaggregated layout takes t_c - t_d off each of the O steps of a
  request, so it removes I = O (t_c - t_d) per request, and it moves the
  prompt KV once: t_kv = alpha + P b / R for link rate R and latency alpha.

Moving the KV cache costs less than the interference that it removes when
t_kv < I. The link keeps up when (D / O) t_kv <= t_d. The layout needs
(D / O) t_p / t_d prefill GPUs for each decode GPU, so it uses more GPUs:
the model compares latency per request, not throughput per GPU.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .collective_config import CollectiveModelConfig, System
from .collective_config import parse_config as parse_link_config
from .collective_schedule import CollectiveError
from .inference_capacity import admit_sequence_lengths
from .inference_kv import InferenceCapacityError, KVCacheLayout
from .inference_protocol import InferenceProtocol
from .inference_speculative import SpeculativePlan
from .inference_work import (
    estimate_decode_memory_traffic,
    estimate_decode_step_work,
    estimate_prefill_work,
)
from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_sha256, loads_strict, read_bounded
from .matmul_model_traffic import ratio_mapping
from .prefix_cache_blocks import PrefixCacheError, require
from .prefix_cache_config import (
    REFERENCE_ROLES,
    DisaggregationSpec,
    PrefixCacheConfig,
)
from .triton_tc_config import Device, TcModelConfig
from .triton_tc_config import parse_config as parse_device_config
from .triton_tc_kernel import TritonTcError

GIGA = 10**9
MAX_REFERENCE_BYTES = 64 * 1024
LINKS = ("nvlink", "infiniband")
VERDICTS = ("disaggregate", "link-bound", "colocate")
# An A100 (sm_80) has NVLink 3 and an H100 (sm_90) has NVLink 4.
NVLINK_GENERATION = {"sm_80": 3, "sm_90": 4}


def read_references(spec: DisaggregationSpec, base: Path) -> dict[str, dict]:
    """Read the referenced configs in ``base`` and check each pinned digest."""

    require(type(spec) is DisaggregationSpec, "spec must be DisaggregationSpec")
    require(isinstance(base, Path), "base must be pathlib.Path")
    references: dict[str, dict] = {}
    for reference in spec.references:
        try:
            payload = read_bounded(
                base / reference.file, limit=MAX_REFERENCE_BYTES, label=reference.file
            )
            content = loads_strict(payload, label=reference.file)
        except KernelLaunchError as error:
            raise PrefixCacheError(str(error)) from error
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


def model_plan(content: object) -> InferenceProtocol:
    """Build the Day 61 plan from its JSON, as ``load_inference_protocol`` does."""

    require(isinstance(content, Mapping), "the model plan must be a JSON object")
    values = dict(content)
    require(
        type(values.get("request_lengths")) is list,
        "request_lengths must be a JSON array",
    )
    require(
        type(values.get("speculative")) is dict, "speculative must be a JSON object"
    )
    values["request_lengths"] = tuple(values["request_lengths"])
    try:
        values["speculative"] = SpeculativePlan(**values["speculative"])
        return InferenceProtocol(**values)
    except (InferenceCapacityError, TypeError) as error:
        raise PrefixCacheError(f"invalid model plan: {error}") from error


@dataclass(frozen=True)
class DisaggInputs:
    """The parsed earlier configs, the model grid and the GPU and system of each pair."""

    spec: DisaggregationSpec
    plan: InferenceProtocol
    devices: TcModelConfig
    links: CollectiveModelConfig
    pairs: tuple[tuple[Device, System], ...]


def _device(devices: TcModelConfig, key: str) -> Device:
    for device in devices.devices:
        if device.key == key:
            return device
    raise PrefixCacheError(f"the device config declares no device {key!r}")


def build_inputs(spec: DisaggregationSpec, references: Mapping) -> DisaggInputs:
    """Parse the referenced configs with their own loaders and check the grid.

    Each pair must join a GPU to a system of the same NVLink generation, and
    D streams of P + O tokens must fit the KV bytes of the Day 61 budget.
    """

    require(type(spec) is DisaggregationSpec, "spec must be DisaggregationSpec")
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
    plan = model_plan(references["model_plan"]["content"])
    try:
        devices = parse_device_config(references["devices"]["content"])
    except (TritonTcError, TypeError) as error:
        raise PrefixCacheError(f"invalid device config: {error}") from error
    try:
        links = parse_link_config(references["links"]["content"])
    except (CollectiveError, TypeError) as error:
        raise PrefixCacheError(f"invalid link config: {error}") from error
    require(plan.bytes_per_element == 2, "the model plan must store 2-byte values")
    pairs = []
    for pair in spec.pairs:
        device = _device(devices, pair.device)
        try:
            system = links.system(pair.system)
        except CollectiveError as error:
            raise PrefixCacheError(str(error)) from error
        require(
            NVLINK_GENERATION.get(device.target) == system.nvlink_generation,
            f"{pair.device} ({device.target}) is not a GPU of {pair.system}, "
            f"which has NVLink {system.nvlink_generation}",
        )
        pairs.append((device, system))
    for prompt in spec.prompt_tokens:
        for output in spec.output_tokens:
            require(
                prompt + output <= plan.context_tokens,
                f"{prompt} + {output} tokens exceed the {plan.context_tokens}-token "
                "context of the model plan",
            )
            decision = admit_sequence_lengths(
                plan.device_budget,
                plan.kv_layout,
                (prompt + output,) * spec.decode_streams,
            )
            require(
                decision.admitted,
                f"{spec.decode_streams} streams of {prompt + output} tokens need "
                f"{decision.requested_bytes} KV bytes, more than the "
                f"{decision.capacity_bytes} of the Day 61 budget",
            )
    return DisaggInputs(spec, plan, devices, links, tuple(pairs))


def load_inputs(config: PrefixCacheConfig, base: Path) -> tuple[DisaggInputs, dict]:
    """Read and check the referenced configs; return the inputs and the references."""

    require(type(config) is PrefixCacheConfig, "config must be PrefixCacheConfig")
    references = read_references(config.disaggregation, base)
    return build_inputs(config.disaggregation, references), references


def _ms(value: Fraction) -> dict[str, object]:
    return ratio_mapping(value * 1000)


def _gb(value: Fraction) -> dict[str, object]:
    return ratio_mapping(value / GIGA)


def _bound(compute: Fraction, memory: Fraction) -> str:
    return "compute" if compute >= memory else "memory"


@dataclass(frozen=True)
class LinkCell:
    """Moving one prompt's KV over one link, against the interference it removes."""

    link: str
    bytes_per_second: Fraction
    latency_seconds: Fraction
    kv_move_seconds: Fraction
    link_share: Fraction
    interference_removed_seconds: Fraction

    @property
    def costs_less(self) -> bool:
        return self.kv_move_seconds < self.interference_removed_seconds

    @property
    def keeps_up(self) -> bool:
        return self.link_share <= 1

    @property
    def verdict(self) -> str:
        """Return disaggregate, link-bound (the link cannot keep up) or colocate."""

        if not self.costs_less:
            return "colocate"
        return "disaggregate" if self.keeps_up else "link-bound"

    @property
    def break_even_bytes_per_second(self) -> Fraction | None:
        """Return the link rate at which the move costs the interference it removes.

        Above this rate the move costs less, and below it the move costs more.
        With no interference beyond the latency, no link rate is fast enough,
        so there is no such rate.
        """

        spare = self.interference_removed_seconds - self.latency_seconds
        if spare <= 0:
            return None
        moved = (self.kv_move_seconds - self.latency_seconds) * self.bytes_per_second
        return moved / spare

    def to_mapping(self) -> dict[str, object]:
        even = self.break_even_bytes_per_second
        return {
            "link": self.link,
            "rate_gb_per_second": _gb(self.bytes_per_second),
            "latency_microseconds": ratio_mapping(self.latency_seconds * 10**6),
            "kv_move_ms": _ms(self.kv_move_seconds),
            "link_share": ratio_mapping(self.link_share),
            "moving_costs_less": self.costs_less,
            "link_keeps_up": self.keeps_up,
            "break_even_gb_per_second": None if even is None else _gb(even),
            "verdict": self.verdict,
        }


@dataclass(frozen=True)
class ModelCell:
    """One GPU, prompt length and output length of the model grid."""

    device: str
    system: str
    prompt_tokens: int
    output_tokens: int
    decode_streams: int
    context_tokens: int
    kv_bytes_per_token: int
    prefill_compute_seconds: Fraction
    prefill_memory_seconds: Fraction
    decode_compute_seconds: Fraction
    decode_memory_seconds: Fraction
    colocated_compute_seconds: Fraction
    links: tuple[LinkCell, ...]

    @property
    def prefill_seconds(self) -> Fraction:
        return max(self.prefill_compute_seconds, self.prefill_memory_seconds)

    @property
    def decode_seconds(self) -> Fraction:
        return max(self.decode_compute_seconds, self.decode_memory_seconds)

    @property
    def colocated_seconds(self) -> Fraction:
        return max(self.colocated_compute_seconds, self.decode_memory_seconds)

    @property
    def arrivals_per_step(self) -> Fraction:
        return Fraction(self.decode_streams, self.output_tokens)

    @property
    def interference_step_seconds(self) -> Fraction:
        return self.colocated_seconds - self.decode_seconds

    @property
    def interference_removed_seconds(self) -> Fraction:
        return self.output_tokens * self.interference_step_seconds

    @property
    def tail_itl_unchunked_seconds(self) -> Fraction:
        """Return one decode step that a whole unchunked prefill joins."""

        return self.decode_seconds + self.prefill_seconds

    @property
    def prefill_gpus(self) -> Fraction:
        """Return the prefill GPUs that one decode GPU needs in steady state."""

        return self.arrivals_per_step * self.prefill_seconds / self.decode_seconds

    def link(self, name: str) -> LinkCell:
        for cell in self.links:
            if cell.link == name:
                return cell
        raise PrefixCacheError(f"the cell has no link {name!r}")

    def to_mapping(self) -> dict[str, object]:
        return {
            "device": self.device,
            "system": self.system,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "decode_streams": self.decode_streams,
            "context_tokens": self.context_tokens,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "prompt_kv_bytes": self.prompt_tokens * self.kv_bytes_per_token,
            "prefill_ms": _ms(self.prefill_seconds),
            "prefill_bound": _bound(
                self.prefill_compute_seconds, self.prefill_memory_seconds
            ),
            "decode_step_ms": _ms(self.decode_seconds),
            "decode_bound": _bound(
                self.decode_compute_seconds, self.decode_memory_seconds
            ),
            "colocated_step_ms": _ms(self.colocated_seconds),
            "colocated_bound": _bound(
                self.colocated_compute_seconds, self.decode_memory_seconds
            ),
            "interference_per_step_ms": _ms(self.interference_step_seconds),
            "interference_removed_ms": _ms(self.interference_removed_seconds),
            "tail_itl_unchunked_ms": _ms(self.tail_itl_unchunked_seconds),
            "prefill_gpus_per_decode_gpu": ratio_mapping(self.prefill_gpus),
            "links": [cell.to_mapping() for cell in self.links],
        }


def model_cells(inputs: DisaggInputs) -> tuple[ModelCell, ...]:
    """Apply the formulas of the module docstring to every cell of the grid."""

    require(type(inputs) is DisaggInputs, "inputs must be DisaggInputs")
    spec, plan = inputs.spec, inputs.plan
    streams = spec.decode_streams
    shape = {
        "parameter_count": plan.parameter_count,
        "layers": plan.layers,
        "query_heads": plan.query_heads,
        "head_dim": plan.head_dim,
    }
    per_token = plan.kv_layout.bytes_per_token_per_sequence
    cells = []
    for device, system in inputs.pairs:
        peak = device.path(spec.math_path).dense_tflops * 10**12
        bandwidth = device.bandwidth_gbps * GIGA
        rates = {
            "nvlink": (
                system.nvlink_bytes_per_second,
                inputs.links.latency.nvlink / 10**6,
            ),
            "infiniband": (
                system.port_bytes_per_second,
                inputs.links.latency.network / 10**6,
            ),
        }
        for prompt in spec.prompt_tokens:
            prefill = estimate_prefill_work(
                **shape, sequence_tokens=prompt, batch_size=1
            ).total_flops
            for output in spec.output_tokens:
                context = prompt + output // 2
                cache = KVCacheLayout(
                    plan.layers,
                    plan.kv_heads,
                    plan.head_dim,
                    context,
                    streams,
                    plan.bytes_per_element,
                )
                decode = estimate_decode_step_work(
                    **shape, context_tokens=context, batch_size=streams
                ).total_flops
                traffic = estimate_decode_memory_traffic(
                    parameter_count=plan.parameter_count,
                    weight_bytes_per_parameter=plan.bytes_per_element,
                    cache=cache,
                )
                arrivals = Fraction(streams, output)
                memory = Fraction(traffic.total_bytes) / bandwidth
                colocated = (decode + arrivals * prefill) / peak
                removed = output * (
                    max(colocated, memory) - max(Fraction(decode) / peak, memory)
                )
                decode_seconds = max(Fraction(decode) / peak, memory)
                links = []
                for name in LINKS:
                    rate, latency = rates[name]
                    move = latency + Fraction(prompt * per_token) / rate
                    links.append(
                        LinkCell(
                            link=name,
                            bytes_per_second=rate,
                            latency_seconds=latency,
                            kv_move_seconds=move,
                            link_share=arrivals * move / decode_seconds,
                            interference_removed_seconds=removed,
                        )
                    )
                cells.append(
                    ModelCell(
                        device=device.key,
                        system=system.key,
                        prompt_tokens=prompt,
                        output_tokens=output,
                        decode_streams=streams,
                        context_tokens=context,
                        kv_bytes_per_token=per_token,
                        prefill_compute_seconds=Fraction(prefill) / peak,
                        prefill_memory_seconds=Fraction(traffic.weight_bytes)
                        / bandwidth,
                        decode_compute_seconds=Fraction(decode) / peak,
                        decode_memory_seconds=memory,
                        colocated_compute_seconds=colocated,
                        links=tuple(links),
                    )
                )
    return tuple(cells)


def inputs_mapping(inputs: DisaggInputs) -> dict[str, object]:
    """Return the values that the formulas use, each one traced to its config."""

    require(type(inputs) is DisaggInputs, "inputs must be DisaggInputs")
    plan = inputs.plan
    latency = inputs.links.latency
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
            "weight_bytes": plan.parameter_count * plan.bytes_per_element,
            "kv_bytes_per_token": plan.kv_layout.bytes_per_token_per_sequence,
            "kv_budget_bytes": plan.device_budget.kv_bytes,
        },
        "pairs": [
            {
                "device": device.key,
                "device_name": device.name,
                "target": device.target,
                "math_path": inputs.spec.math_path,
                "peak_tflops": ratio_mapping(
                    device.path(inputs.spec.math_path).dense_tflops
                ),
                "memory_gb_per_second": ratio_mapping(device.bandwidth_gbps),
                "system": system.key,
                "nvlink_gb_per_second": _gb(system.nvlink_bytes_per_second),
                "infiniband_port_gb_per_second": _gb(system.port_bytes_per_second),
                "nvlink_latency_microseconds": ratio_mapping(latency.nvlink),
                "network_latency_microseconds": ratio_mapping(latency.network),
            }
            for device, system in inputs.pairs
        ],
    }
