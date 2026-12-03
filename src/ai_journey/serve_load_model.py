"""Model the KV bytes and the decode work of each batch size with Day 61 code.

The run measures time. This module computes, without a clock, three
quantities of the same engine and schedule, so that the guide can set
the measured throughput beside exact arithmetic:

- ``inference_kv.KVCacheLayout`` gives the key and value bytes of one
  token in one slot, and the bytes that ``B`` slots of ``slot_tokens``
  allocate. The engine's own count of its tensors must equal them;
- ``serve_load_mix.resident_tokens`` gives the KV entries that the
  running requests hold at the end of each tick: the peak, and the mean
  share of the allocated entries;
- ``inference_work.estimate_decode_step_work`` and
  ``estimate_decode_memory_traffic`` give the FLOPs and the compulsory
  bytes of one decode step of ``B`` slots over the whole slot, which the
  engine attends. They count 2 FLOPs and one read of each weight for each
  step, the Day 61 estimate.

All ``B`` rows of a step share one read of the weights. So the weight
bytes for each output token fall as ``1 / B`` when every slot is busy.
These numbers are a model of the engine, not a measurement, and no
number here is a vLLM or GPU number. Nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

from .inference_kv import InferenceCapacityError, KVCacheLayout
from .inference_work import estimate_decode_memory_traffic, estimate_decode_step_work
from .serve_load_config import ELEMENT_BYTES, ServeLoadConfig, ServeLoadError
from .serve_load_mix import LoadRequest, Schedule, resident_tokens

MODEL_RULE = (
    "kv bytes from inference_kv.KVCacheLayout(layers, kv_heads=head_count, "
    "head_dim, context_tokens=slot_tokens, batch_size=B, bytes_per_element=4); "
    "resident tokens from serve_load_mix.resident_tokens; decode FLOPs and "
    "bytes from inference_work.estimate_decode_step_work and "
    "estimate_decode_memory_traffic with context_tokens=slot_tokens and 4 "
    "bytes for each weight; weight bytes per output token = weight bytes / B"
)
MODEL_BOUNDARY = (
    "An analytical model of this engine and schedule from the Day 61 helpers. "
    "No clock, cache counter or device measured these numbers."
)


def batch_model(
    config: ServeLoadConfig,
    requests: tuple[LoadRequest, ...],
    schedule: Schedule,
    parameter_count: int,
) -> dict[str, object]:
    """The KV and decode-step model of one batch size."""

    if not isinstance(config, ServeLoadConfig) or not isinstance(schedule, Schedule):
        raise TypeError("batch_model needs a ServeLoadConfig and a Schedule")
    spec = config.model
    size = schedule.batch_size
    try:
        layout = KVCacheLayout(
            layers=spec.layer_count,
            kv_heads=spec.head_count,
            head_dim=spec.head_dim,
            context_tokens=config.slot_tokens,
            batch_size=size,
            bytes_per_element=ELEMENT_BYTES,
        )
        work = estimate_decode_step_work(
            parameter_count=parameter_count,
            layers=spec.layer_count,
            query_heads=spec.head_count,
            head_dim=spec.head_dim,
            context_tokens=config.slot_tokens,
            batch_size=size,
        )
        traffic = estimate_decode_memory_traffic(
            parameter_count=parameter_count,
            weight_bytes_per_parameter=ELEMENT_BYTES,
            cache=layout,
        )
    except (InferenceCapacityError, TypeError) as error:
        raise ServeLoadError(f"batch model: {error}") from error
    resident = resident_tokens(requests, schedule)
    entries = len(resident) * size * config.slot_tokens
    return {
        "batch_size": size,
        "kv_bytes_per_token": layout.bytes_per_token_per_sequence,
        "kv_allocated_bytes": layout.total_bytes,
        "kv_peak_resident_tokens": max(resident),
        "kv_mean_resident_fraction": float(Fraction(sum(resident), entries)),
        "decode_step_flops": work.total_flops,
        "decode_step_bytes": traffic.total_bytes,
        "decode_flops_per_byte": float(traffic.arithmetic_intensity(work)),
        "weight_bytes_per_output_token": float(Fraction(traffic.weight_bytes, size)),
    }


def batch_models(
    config: ServeLoadConfig,
    requests: tuple[LoadRequest, ...],
    schedules: Mapping[int, Schedule],
    parameter_count: int,
) -> list[dict[str, object]]:
    """One model row for each declared batch size, in config order."""

    sizes: Sequence[int] = config.load.batch_sizes
    if sorted(schedules) != list(sizes):
        raise ServeLoadError("one schedule for each declared batch size")
    return [
        batch_model(config, requests, schedules[size], parameter_count)
        for size in sizes
    ]
