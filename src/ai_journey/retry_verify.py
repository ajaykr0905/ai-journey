"""Check a retry storms report with code of its own.

The verifier does not call the builder. It reads the service samples and
draws the arrivals and the service times with the helpers of the dispatch
and latency tails verifiers. It adds the pulse copies itself, and it runs
each policy with one loop of its own: it keeps the pending events in a
sorted list and the busy-until time of each replica, it counts the
attempts at a replica with a pointer past the finish times that are not
after the send, and it keeps the retry budget as two counters. It
computes the phases and the recovery time from the arrival indices. It
checks some invariants of the model, and then it compares the canonical
JSON bytes of the whole report and the seal.
"""

from __future__ import annotations

import json
from bisect import insort
from fractions import Fraction
from hashlib import sha256

from .arrivals_draws import DRAW_RULE
from .dispatch_draws import SAMPLE_RULE, DispatchError
from .dispatch_verify import _arrivals, _canonical, _decimal, _draw, _rank
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples
from .retry_config import RetryConfig, parse_config
from .retry_phases import BLOCK_RULE, PHASE_RULE
from .retry_policies import POLICY_RULES
from .retry_pulse import PULSE_RULE
from .retry_recovery import RECOVERY_RULE
from .retry_replicas import EVENT_RULE, FLEET_RULE
from .retry_report import EVIDENCE_BOUNDARY, KIND

DIGEST_FIELD = "report_sha256"
POLICIES = ("no-retry", "immediate", "backoff", "budget")
PHASES = ("before", "pulse", "after")


class RetryVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RetryVerificationError(message)


def _jitter(seed: int, request: int, retry: int, base: int, cap: int) -> int:
    ceiling = min(cap, base << (retry - 1))
    digest = sha256(f"{seed}:jitter:{request}:{retry}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") * (ceiling + 1) // 2**64


def _simulate(
    config: RetryConfig, times: list[int], services: list[int], policy: str
) -> list[list[tuple[int, int, bool]]]:
    """For each request, its attempts as (work, finish, timed out)."""

    n, tau = config.replicas, config.timeout_ns
    busy = [0] * n
    finishes: list[list[int]] = [[] for _ in range(n)]
    gone = [0] * n
    found: list[list[tuple[int, int, bool]]] = [[] for _ in times]
    pending = sorted((time, index, 0, 0) for index, time in enumerate(times))
    firsts = retries = 0
    while pending:
        time, request, number, kind = pending.pop(0)
        if kind == 0:
            firsts += number == 0
            for replica, items in enumerate(finishes):
                while gone[replica] < len(items) and items[gone[replica]] <= time:
                    gone[replica] += 1
            held = [len(items) - gone[r] for r, items in enumerate(finishes)]
            replica = held.index(min(held))
            finish = max(time, busy[replica]) + services[request]
            busy[replica] = finish
            finishes[replica].append(finish)
            late = finish - time > tau
            found[request].append((services[request], finish, late))
            if late:
                insort(pending, (time + tau, request, number, 1))
            continue
        retry = number + 1
        if policy == "no-retry" or retry > config.max_retries:
            continue
        if policy == "budget":
            if (retries + 1) * config.ratio.denominator > (
                config.ratio.numerator * firsts
            ):
                continue
            retries += 1
        delay = 0
        if policy == "backoff":
            delay = _jitter(
                config.seed,
                request,
                retry,
                config.backoff.base_ns,
                config.backoff.cap_ns,
            )
        insort(pending, (time + delay, request, retry, 0))
    return found


def _numbers(
    found: list[list[tuple[int, int, bool]]],
    times: list[int],
    chosen: list[int],
    percentiles: tuple[str, ...],
) -> dict[str, object]:
    _require(bool(chosen), "a phase has no request")
    attempts = sum(len(found[index]) for index in chosen)
    busy = sum(work for index in chosen for work, _, _ in found[index])
    wasted = sum(work for index in chosen for work, _, late in found[index] if late)
    latencies = []
    for index in chosen:
        good = [finish for _, finish, late in found[index] if not late]
        if good:
            latencies.append(good[0] - times[index])
    return {
        "requests": len(chosen),
        "attempts": attempts,
        "retries": attempts - len(chosen),
        "amplification": _decimal(Fraction(attempts, len(chosen)), 3),
        "successes": len(latencies),
        "success_rate": _decimal(Fraction(len(latencies), len(chosen)), 4),
        "first_try_successes": sum(1 for index in chosen if not found[index][0][2]),
        "busy_ns": busy,
        "wasted_ns": wasted,
        "wasted_share": _decimal(Fraction(wasted, busy), 4),
        "latency_ns": [
            {
                "percentile": item,
                "latency_ns": _rank(latencies, item) if latencies else None,
            }
            for item in percentiles
        ],
    }


def _row(config: RetryConfig, load: str, samples: list[int]) -> dict[str, object]:
    average = Fraction(sum(samples), len(samples))
    p = Fraction(load) * config.replicas * config.slot_ns / average
    _require(0 < p < 1, f"the load {load} needs p in (0, 1)")
    arrivals = _arrivals(config.seed, config.requests, config.slot_ns, p)
    start, end, copies = config.pulse.start, config.pulse.end, config.pulse.copies
    owners = []
    for index in range(len(arrivals)):
        owners += [index] * (copies if start <= index < end else 1)
    times = [arrivals[index] for index in owners]
    services = [
        samples[_draw(f"{config.seed}:service:{index}", len(samples))]
        for index in range(len(times))
    ]
    phase_of = [
        "before" if owner < start else "pulse" if owner < end else "after"
        for owner in owners
    ]
    end_ns = arrivals[end]
    blocks = []
    for policy in POLICIES:
        found = _simulate(config, times, services, policy)
        phases = [
            {
                "phase": name,
                **_numbers(
                    found,
                    times,
                    [i for i, item in enumerate(phase_of) if item == name],
                    config.percentiles,
                ),
            }
            for name in PHASES
        ]
        after = [i for i, item in enumerate(phase_of) if item == "after"]
        recovery = None
        run = config.recovery_run
        for place in range(len(after) - run + 1):
            if all(not found[i][0][2] for i in after[place : place + run]):
                recovery = times[after[place]] - end_ns
                break
        whole = _numbers(found, times, list(range(len(times))), config.percentiles)
        _require(
            whole["attempts"] <= (config.max_retries + 1) * len(times),
            f"{policy} sent more than k + 1 attempts for a request",
        )
        if policy == "budget":
            _require(
                whole["retries"] <= config.ratio * len(times),
                "the budget sent more retries than its fraction",
            )
        if policy == "no-retry":
            _require(whole["retries"] == 0, "no-retry sent a retry")
        blocks.append(
            {
                "policy": policy,
                **whole,
                "phases": phases,
                "recovered": recovery is not None,
                "recovery_ns": recovery,
            }
        )
    return {
        "load": load,
        "pulse_load": _decimal(copies * Fraction(load), 3),
        "retry_load": _decimal((config.max_retries + 1) * Fraction(load), 3),
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "requests": len(times),
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "pulse_start_ns": arrivals[start],
        "pulse_end_ns": end_ns,
        "after_span_ns": arrivals[-1] - end_ns,
        "policies": blocks,
    }


def verify_report(
    report: object, source_payload: bytes, *, config: RetryConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except DispatchError as error:
        raise RetryVerificationError(f"the report config is not valid: {error}")
    if config is not None:
        _require(
            declared.config_sha256 == config.config_sha256,
            "the report config is not the given config",
        )
    _require(
        sha256(source_payload).hexdigest() == declared.source_sha256,
        "the source file does not match the config SHA-256",
    )
    try:
        source = json.loads(source_payload)
        pooled = _samples(source)
    except (ValueError, LatencyTailsVerificationError) as error:
        raise RetryVerificationError(f"the source is not valid: {error}")
    _require(declared.side in pooled, f"the source has no side {declared.side!r}")
    samples = pooled[declared.side][declared.metric]
    services = [
        samples[_draw(f"{declared.seed}:service:{index}", len(samples))]
        for index in range(declared.requests)
    ]
    expected = {
        "schema_version": 1,
        "kind": KIND,
        "config": declared.to_mapping(),
        "config_sha256": declared.config_sha256,
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
        "rules": {
            "arrivals": DRAW_RULE,
            "service": SAMPLE_RULE,
            "pulse": PULSE_RULE,
            "fleet": FLEET_RULE,
            "events": EVENT_RULE,
            "policies": {name: POLICY_RULES[name] for name in POLICIES},
            "block": BLOCK_RULE,
            "phase": PHASE_RULE,
            "recovery": RECOVERY_RULE,
            "percentile": NEAREST_RANK_RULE,
        },
        "service": {
            "samples": len(samples),
            "sample_mean_ns": _decimal(Fraction(sum(samples), len(samples)), 1),
            "drawn_mean_ns": _decimal(Fraction(sum(services), len(services)), 1),
            "percentiles": [
                {"percentile": item, "service_ns": _rank(services, item)}
                for item in declared.percentiles
            ],
        },
        "rows": [_row(declared, load, samples) for load in declared.loads],
    }
    seal = sha256(_canonical(expected)).hexdigest()
    _require(report.get(DIGEST_FIELD) == seal, "the report seal does not match")
    expected[DIGEST_FIELD] = seal
    _require(
        _canonical(report) == _canonical(expected),
        "the report does not match its rebuild",
    )
    return {
        "report_sha256": seal,
        "rows": len(expected["rows"]),
        "requests": declared.requests,
        "policies": len(POLICIES),
        "recovered": sum(
            item["recovered"] for row in expected["rows"] for item in row["policies"]
        ),
    }
