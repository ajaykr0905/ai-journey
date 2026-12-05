"""Reduce the Day 88 passes to latency statistics, acceptance and the speedup parts.

A pass serves every request once, one after another. For request ``j``
with ``n`` output tokens, the engine keeps three times:

- ``ttft_ns``: from its start to its first token on the host;
- ``draft_ns``: the draft phase of all its steps;
- ``verify_ns``: the verify phase of all its steps. The phase ends after
  the accepted tokens reach the host and both caches roll back.

So the end-to-end latency is ``ttft_ns + draft_ns + verify_ns`` and the
time per output token is ``(draft_ns + verify_ns) // (n - 1)``, the mean
of ``vllm bench serve``. The statistics are the nearest-rank values of
``serve_load_stats.summarize``: count, min, p25, median, p75, p90, max and
IQR = p75 - p25.

The acceptance figures follow the vLLM per-request metrics page
(``docs/features/speculative_decoding/acceptance_metrics.md``): a verify
step is a step with one or more drafts, the acceptance rate is accepted
over drafted tokens, and the mean acceptance length is
``1 + accepted / verify steps``. vLLM also counts no step without drafts.

The speedup parts explain a speedup with one exact identity. Over all
timed passes, a plain step costs ``plain_step_ns``. A step of a side costs
``draft_cost + verify_cost`` plain steps and returns ``tokens_per_step``
tokens. Then ``pooled_speedup = tokens_per_step / step_cost``, which
equals the plain decode time over the decode time of the side. Every
float comes from an exact fraction, so a verifier with its own code gets
the same bits. Nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from .serve_load_config import ServeLoadError
from .serve_load_stats import summarize as summarize_ns
from .spec_decode_config import SpecDecodeError
from .spec_decode_mix import KINDS, MixRequest

METRIC_RULE = (
    "for a request with n output tokens: ttft_ns runs from its start to its "
    "first token on the host; draft_ns and verify_ns sum the draft and verify "
    "phases of its steps; e2e_ns = ttft_ns + draft_ns + verify_ns; tpot_ns = "
    "(draft_ns + verify_ns) // (n - 1); the decode_ns and e2e_ns of a pass sum "
    "those of its requests; each side pools every request of its timed passes"
)
STATISTICS_RULE = (
    "nearest rank: sorted samples[ceil(p * n / 100) - 1] for p in 25, 50, 75 "
    "and 90; median is p50 and IQR is p75 - p25; no interpolation"
)
ACCEPTANCE_RULE = (
    "a step with d >= 1 drafts is a verify step, a step with d = 0 a plain "
    "step; acceptance_rate = accepted / drafted tokens; "
    "accepted_per_verify_step = accepted / verify steps; "
    "mean_acceptance_length = 1 + accepted / verify steps; tokens_per_step = "
    "output tokens after the first / steps; histogram[j] counts the verify "
    "steps that accepted j drafts; lookup_hit_share = verify steps / steps"
)
SPEEDUP_RULE = (
    "speedup = median decode_ns of the plain side / median decode_ns of the "
    "side on the same device, and e2e_speedup the same with the pass sums of "
    "e2e_ns; over all timed passes, plain_step_ns = plain decode_ns / plain "
    "steps, draft_cost and verify_cost = draft_ns and verify_ns of the side / "
    "(steps * plain_step_ns), step_cost = draft_cost + verify_cost and "
    "pooled_speedup = tokens_per_step / step_cost"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpecDecodeError(message)


def ratio(numerator: int, denominator: int) -> float:
    """The float of an exact fraction of two integers."""

    return float(Fraction(numerator, denominator))


def summarize(samples: Sequence[int]) -> dict[str, int]:
    try:
        return summarize_ns(samples)
    except ServeLoadError as error:
        raise SpecDecodeError(str(error)) from error


def _acceptance(
    pairs: Sequence[tuple[int, int]], tokens: int, draft_tokens: int
) -> dict[str, object]:
    drafted = sum(count for count, _ in pairs)
    accepted = sum(count for _, count in pairs)
    verify = sum(1 for count, _ in pairs if count)
    histogram = [0] * (draft_tokens + 1)
    for count, taken in pairs:
        if count:
            histogram[taken] += 1
    steps = len(pairs)
    return {
        "steps": steps,
        "verify_steps": verify,
        "drafted_tokens": drafted,
        "accepted_tokens": accepted,
        "acceptance_rate": ratio(accepted, drafted) if drafted else None,
        "accepted_per_verify_step": ratio(accepted, verify) if verify else None,
        "mean_acceptance_length": ratio(verify + accepted, verify) if verify else None,
        "tokens_per_step": ratio(tokens, steps),
        "lookup_hit_share": ratio(verify, steps),
        "histogram": histogram,
    }


def acceptance(
    requests: Sequence[MixRequest],
    trace: Sequence[tuple[Sequence[int], Sequence[int]]],
    draft_tokens: int,
) -> dict[str, object]:
    """The acceptance figures of one speculative side, overall and by kind."""

    _require(len(trace) == len(requests), "one trace entry for each request")
    pooled: dict[str, list[tuple[int, int]]] = {"all": [], **{k: [] for k in KINDS}}
    tokens = {"all": 0, **{kind: 0 for kind in KINDS}}
    for request, (drafted, accepted) in zip(requests, trace):
        _require(
            len(drafted) == len(accepted)
            and sum(accepted) + len(accepted) == request.output_tokens - 1,
            f"the trace of {request.request_id} must return each output token",
        )
        pairs = list(zip(drafted, accepted))
        pooled["all"].extend(pairs)
        pooled[request.kind].extend(pairs)
        tokens["all"] += request.output_tokens - 1
        tokens[request.kind] += request.output_tokens - 1
    return {
        name: _acceptance(pairs, tokens[name], draft_tokens)
        for name, pairs in pooled.items()
    }


def request_times(
    requests: Sequence[MixRequest], times: Sequence[Sequence[int]]
) -> dict[str, list[int]]:
    """TTFT, TPOT and end-to-end latency of each request of one pass."""

    _require(len(times) == len(requests), "one time triple for each request")
    found: dict[str, list[int]] = {"ttft_ns": [], "tpot_ns": [], "e2e_ns": []}
    for request, (ttft, draft, verify) in zip(requests, times):
        found["ttft_ns"].append(ttft)
        found["tpot_ns"].append((draft + verify) // (request.output_tokens - 1))
        found["e2e_ns"].append(ttft + draft + verify)
    return found


def side_statistics(
    requests: Sequence[MixRequest], passes: Sequence[Sequence[Sequence[int]]]
) -> dict[str, object]:
    """Pool the timed passes of one side into its latency row."""

    _require(bool(passes), "a side needs at least one timed pass")
    pooled: dict[str, list[int]] = {"ttft_ns": [], "tpot_ns": [], "e2e_ns": []}
    decode, e2e = [], []
    totals = {"ttft_ns": 0, "draft_ns": 0, "verify_ns": 0}
    for times in passes:
        for name, values in request_times(requests, times).items():
            pooled[name].extend(values)
        decode.append(sum(draft + verify for _, draft, verify in times))
        e2e.append(sum(sum(triple) for triple in times))
        for ttft, draft, verify in times:
            totals["ttft_ns"] += ttft
            totals["draft_ns"] += draft
            totals["verify_ns"] += verify
    return {
        "timed_passes": len(passes),
        "ttft": summarize(pooled["ttft_ns"]),
        "tpot": summarize(pooled["tpot_ns"]),
        "e2e": summarize(pooled["e2e_ns"]),
        "pass_decode": summarize(decode),
        "pass_e2e": summarize(e2e),
        "totals": totals,
    }


def speedup_parts(plain: dict, side: dict, passes: int) -> dict[str, object]:
    """Explain the speedup of one speculative side over the plain side.

    ``plain`` and ``side`` are side records with their statistics and
    acceptance; ``passes`` is the timed pass count of each.
    """

    plain_steps = plain["acceptance"]["all"]["steps"] * passes
    plain_ns = plain["totals"]["draft_ns"] + plain["totals"]["verify_ns"]
    figures = side["acceptance"]["all"]
    steps = figures["steps"] * passes
    draft_ns, verify_ns = side["totals"]["draft_ns"], side["totals"]["verify_ns"]
    # A cost in plain steps: (ns / steps) / (plain_ns / plain_steps).
    draft_cost = Fraction(draft_ns * plain_steps, steps * plain_ns)
    verify_cost = Fraction(verify_ns * plain_steps, steps * plain_ns)
    tokens_per_step = Fraction(plain_steps, steps)
    return {
        "side": side["side"],
        "plain_side": plain["side"],
        "speedup": ratio(
            plain["pass_decode"]["median_ns"], side["pass_decode"]["median_ns"]
        ),
        "e2e_speedup": ratio(
            plain["pass_e2e"]["median_ns"], side["pass_e2e"]["median_ns"]
        ),
        "plain_step_ns": ratio(plain_ns, plain_steps),
        "tokens_per_step": float(tokens_per_step),
        "draft_cost": float(draft_cost),
        "verify_cost": float(verify_cost),
        "step_cost": float(draft_cost + verify_cost),
        "pooled_speedup": float(tokens_per_step / (draft_cost + verify_cost)),
    }
