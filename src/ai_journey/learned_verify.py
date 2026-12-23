"""Check a learned speeds report with code of its own.

The verifier does not call the builder. It reads the service samples and
draws the arrivals and the service times with the helpers of the dispatch
and latency tails verifiers. It runs the four reference policies with the
code of the speeds verifier. It runs each learned policy with its own code:
at each arrival it sorts the responses that have finished by their finish
and index, and it moves each estimate with integer division and its own
round half to even. It compares the canonical JSON bytes of the whole
report and the seal.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256

from .arrivals_draws import DRAW_RULE
from .dispatch_draws import CHOICE_RULE, SAMPLE_RULE, DispatchError
from .dispatch_verify import _arrivals, _canonical, _decimal, _draw, _rank
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples
from .learned_config import LearnedConfig, parse_config
from .learned_estimate import ESTIMATE_RULE
from .learned_replicas import LEARNED_RULES, RESPONSE_RULE
from .learned_report import EVIDENCE_BOUNDARY, KIND
from .speeds_fleet import FLEET_RULE
from .speeds_replicas import POLICY_RULES, SPEEDS_RULE
from .speeds_verify import _block
from .speeds_verify import _run as _reference_run

DIGEST_FIELD = "report_sha256"
REFERENCE = (
    "round-robin",
    "weighted-round-robin",
    "shortest-queue",
    "shortest-expected-delay",
)
LEARNED = ("learned-expected-delay", "learned-weighted-round-robin", "peak-ewma")
SCALE = 10**6


class LearnedVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LearnedVerificationError(message)


def _half_even(value: Fraction) -> int:
    """The nearest integer to ``value``, and the even one on a tie."""

    whole, rest = divmod(value.numerator, value.denominator)
    twice = 2 * rest
    if twice > value.denominator or (twice == value.denominator and whole % 2):
        whole += 1
    return whole


def _move(estimate: int | None, value: int, alpha: Fraction, peak: bool) -> int:
    if estimate is None or (peak and value > estimate):
        return value
    return estimate + _half_even(alpha * (value - estimate))


def _with_prior(known: list[int | None]) -> list[Fraction]:
    found = [value for value in known if value is not None]
    prior = Fraction(sum(found), len(found)) if found else Fraction(1)
    return [prior if value is None else Fraction(value) for value in known]


def _learned_run(
    arrivals: list[int],
    services: list[int],
    fleet: tuple[int, ...],
    name: str,
    alpha: Fraction,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int | None]]:
    n = len(fleet)
    peak = name == "peak-ewma"
    known: list[int | None] = [None] * n
    current = [0] * n
    done: list[list[int]] = [[] for _ in fleet]
    open_responses: list[tuple[int, int, int, int]] = []
    waits, sojourns, held, chosen, busy = [], [], [], [], [0] * n

    def apply(ready: list[tuple[int, int, int, int]]) -> None:
        for _, _, replica, value in sorted(ready):
            known[replica] = _move(known[replica], value, alpha, peak)

    for index, (arrival, service) in enumerate(zip(arrivals, services)):
        apply([item for item in open_responses if item[0] <= arrival])
        open_responses = [item for item in open_responses if item[0] > arrival]
        counts = [len(times) - bisect_right(times, arrival) for times in done]
        estimate = _with_prior(known)
        if name == "learned-weighted-round-robin":
            fastest = min(estimate)
            weights = [max(1, _half_even(SCALE * fastest / e)) for e in estimate]
            best = 0
            for replica in range(n):
                current[replica] += weights[replica]
                if current[replica] > current[best]:
                    best = replica
            current[best] -= sum(weights)
            replica = best
        else:
            replica = min(range(n), key=lambda r: ((counts[r] + 1) * estimate[r], r))
        cost = service * fleet[replica]
        start = max(arrival, done[replica][-1] if done[replica] else 0)
        finish = start + cost
        waits.append(start - arrival)
        sojourns.append(finish - arrival)
        held.append(counts[replica])
        chosen.append(replica)
        busy[replica] += cost
        done[replica].append(finish)
        value = finish - arrival if peak else cost
        open_responses.append((finish, index, replica, value))
    apply(open_responses)
    return waits, sojourns, held, chosen, busy, known


def _policy(
    name: str,
    fleet: tuple[int, ...],
    percentiles: tuple[str, ...],
    found: tuple[list[int], ...],
) -> dict[str, object]:
    waits, sojourns, held, chosen, busy = found[:5]
    return {
        "policy": name,
        **_block(waits, sojourns, percentiles),
        "max_in_replica": max(held) + 1,
        "requests_per_replica": [chosen.count(r) for r in range(len(fleet))],
        "busy_ns": busy,
    }


def _row(
    config: LearnedConfig,
    fleet: tuple[int, ...],
    load: str,
    samples: list[int],
    services: list[int],
) -> dict[str, object]:
    average = Fraction(sum(samples), len(samples))
    total = sum(Fraction(1, factor) for factor in fleet)
    p = Fraction(load) * total * config.slot_ns / average
    _require(0 < p < 1, f"the load {load} on the fleet {fleet} needs p in (0, 1)")
    arrivals = _arrivals(config.seed, config.requests, config.slot_ns, p)
    reference = [
        _policy(
            name,
            fleet,
            config.percentiles,
            _reference_run(arrivals, services, fleet, name, config.seed),
        )
        for name in REFERENCE
    ]
    learned = []
    for alpha in config.alphas:
        policies = []
        for name in LEARNED:
            found = _learned_run(arrivals, services, fleet, name, Fraction(alpha))
            policies.append(
                {
                    **_policy(name, fleet, config.percentiles, found),
                    "estimates_ns": found[5],
                }
            )
        learned.append({"alpha": alpha, "policies": policies})
    return {
        "fleet": list(fleet),
        "load": load,
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "reference": reference,
        "learned": learned,
    }


def verify_report(
    report: object, source_payload: bytes, *, config: LearnedConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except DispatchError as error:
        raise LearnedVerificationError(f"the report config is not valid: {error}")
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
        raise LearnedVerificationError(f"the source is not valid: {error}")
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
            "choice": CHOICE_RULE,
            "service": SAMPLE_RULE,
            "fleet": FLEET_RULE,
            "speeds": SPEEDS_RULE,
            "reference": {name: POLICY_RULES[name] for name in REFERENCE},
            "response": RESPONSE_RULE,
            "estimate": ESTIMATE_RULE,
            "learned": dict(LEARNED_RULES),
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
        "rows": [
            _row(declared, fleet, load, samples, services)
            for fleet in declared.fleets
            for load in declared.loads
        ],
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
        "alphas": len(declared.alphas),
        "policies": len(LEARNED),
        "reference": len(REFERENCE),
    }
