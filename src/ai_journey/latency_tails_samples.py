"""Rebuild the per-request latency samples of a Day 87 serve-load report.

A Day 87 report keeps the tick durations of each timed pass, not the
latency of each request. The request mix and the closed-loop schedule come
from the config that the report embeds. So the samples follow from the
report alone: the TTFT, TPOT and end-to-end latency of each request of each
timed pass, with the rules of ``serve_load_stats``, and the prompt length
of each sample, so that a report can split the samples by prompt length.

Before it reads a report, this module checks it with the Day 87 verifier.
A tampered or unsealed report gives no samples. Nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Mapping

from .latency_tails_quantiles import LatencyTailsError
from .serve_load_config import ServeLoadError, parse_config
from .serve_load_mix import build_mix, closed_loop_schedule
from .serve_load_stats import request_times
from .serve_load_verify import ServeLoadVerificationError, verify_report

METRICS = ("ttft_ns", "tpot_ns", "e2e_ns")
SOURCE_KIND = "serve_load_test"


def side_samples(report: Mapping[str, object]) -> dict[str, dict[str, list[int]]]:
    """The pooled samples of each side of a verified serve-load report."""

    if not isinstance(report, Mapping) or report.get("kind") != SOURCE_KIND:
        raise LatencyTailsError("the source must be a Day 87 serve-load report")
    try:
        config = parse_config(report["config"])
        verify_report(dict(report), config=config)
    except (KeyError, ServeLoadError, ServeLoadVerificationError) as error:
        raise LatencyTailsError(f"the serve-load report failed its check: {error}")
    requests = build_mix(config)
    result: dict[str, dict[str, list[int]]] = {}
    for side in report["sides"]:
        schedule = closed_loop_schedule(
            requests, side["batch_size"], config.slot_tokens
        )
        pooled: dict[str, list[int]] = {
            name: [] for name in (*METRICS, "prompt_tokens")
        }
        for timed in side["passes"]:
            for name, values in request_times(
                requests, schedule, timed["tick_ns"]
            ).items():
                pooled[name].extend(values)
            pooled["prompt_tokens"].extend(len(request.prompt) for request in requests)
        result[side["side"]] = pooled
    return result
