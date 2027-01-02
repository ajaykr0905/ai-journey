"""Check a speed drift report with code of its own.

The verifier does not call the builder. It reads the service samples and
draws the arrivals and the service times with the helpers of the dispatch
and latency tails verifiers. It picks the load fleet and the change time
itself. It runs each policy with one loop of its own: it counts the
requests at a replica with a bisection of its finish times, it sorts the
responses that have finished by their finish and index, and it moves each
estimate with the integer rounding of the learned speeds verifier. It
splits each run into its phases with the arrival times, and it compares the
canonical JSON bytes of the whole report and the seal.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256

from .arrivals_draws import DRAW_RULE
from .dispatch_draws import SAMPLE_RULE, DispatchError
from .dispatch_verify import _arrivals, _canonical, _decimal, _draw, _rank
from .drift_config import DriftConfig, parse_config
from .drift_phases import PHASE_RULE
from .drift_replicas import DRIFT_RULE, LEARNED_RULES, REFERENCE_RULES, RESPONSE_RULE
from .drift_report import EVIDENCE_BOUNDARY, KIND
from .drift_schedule import SCENARIO_RULE
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples
from .learned_estimate import ESTIMATE_RULE
from .learned_verify import _half_even, _move, _with_prior
from .speeds_fleet import FLEET_RULE
from .speeds_verify import _block, _weights

DIGEST_FIELD = "report_sha256"
REFERENCE = (
    "stale-weighted-round-robin",
    "shortest-queue",
    "stale-expected-delay",
    "current-expected-delay",
)
LEARNED = (
    "learned-expected-delay",
    "learned-weighted-round-robin",
    "peak-ewma",
    "probed-expected-delay",
)
SCALE = 10**6


class DriftVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DriftVerificationError(message)


def _capacity(fleet: tuple[int, ...]) -> Fraction:
    return sum((Fraction(1, factor) for factor in fleet), Fraction(0))


def _smooth(current: list[int], weights: list[int]) -> int:
    """One step of the smooth weighted round-robin of nginx."""

    best = 0
    for replica, weight in enumerate(weights):
        current[replica] += weight
        if current[replica] > current[best]:
            best = replica
    current[best] -= sum(weights)
    return best


class _Run:
    """The per-request lists of one run and the estimates that it learns."""

    def __init__(self, replicas: int) -> None:
        self.waits: list[int] = []
        self.sojourns: list[int] = []
        self.held: list[int] = []
        self.chosen: list[int] = []
        self.work: list[int] = []
        self.known: list[int | None] = [None] * replicas
        self.at_change: list[int | None] | None = None


def _run(
    arrivals: list[int],
    services: list[int],
    before: tuple[int, ...],
    after: tuple[int, ...],
    change_ns: int,
    name: str,
    alpha: Fraction | None,
    probe_every: int | None,
) -> _Run:
    n = len(before)
    found = _Run(n)
    peak = name == "peak-ewma"
    stale = _weights(before)
    current = [0] * n
    last = [-1] * n
    done: list[list[int]] = [[] for _ in range(n)]
    waiting: list[tuple[int, int, int, int]] = []

    def apply(until: int) -> None:
        nonlocal waiting
        ready = sorted(item for item in waiting if item[0] <= until)
        waiting = [item for item in waiting if item[0] > until]
        for finish, _, replica, value in ready:
            last[replica] = max(last[replica], finish)
            if alpha is not None:
                found.known[replica] = _move(found.known[replica], value, alpha, peak)

    def note(until: int) -> None:
        if found.at_change is None and until >= change_ns:
            apply(change_ns)
            found.at_change = list(found.known)
        apply(until)

    for index, (arrival, service) in enumerate(zip(arrivals, services)):
        note(arrival)
        counts = [len(times) - bisect_right(times, arrival) for times in done]
        estimate = _with_prior(found.known)
        if name == "shortest-queue":
            replica = min(range(n), key=lambda r: (counts[r], r))
        elif name == "stale-weighted-round-robin":
            replica = _smooth(current, stale)
        elif name == "learned-weighted-round-robin":
            fastest = min(estimate)
            weights = [max(1, _half_even(SCALE * fastest / e)) for e in estimate]
            replica = _smooth(current, weights)
        elif name == "probed-expected-delay" and index % probe_every == probe_every - 1:
            replica = min(range(n), key=lambda r: (last[r], r))
        else:
            if name == "stale-expected-delay":
                costs = [Fraction(factor) for factor in before]
            elif name == "current-expected-delay":
                costs = [
                    Fraction(f) for f in (after if arrival >= change_ns else before)
                ]
            else:
                costs = estimate
            replica = min(range(n), key=lambda r: ((counts[r] + 1) * costs[r], r))
        start = max(arrival, done[replica][-1] if done[replica] else 0)
        cost = service * (after if start >= change_ns else before)[replica]
        finish = start + cost
        found.waits.append(start - arrival)
        found.sojourns.append(finish - arrival)
        found.held.append(counts[replica])
        found.chosen.append(replica)
        found.work.append(cost)
        done[replica].append(finish)
        waiting.append((finish, index, replica, finish - arrival if peak else cost))
    note(max(change_ns, *[times[-1] for times in done if times]))
    return found


def _balance(
    chosen: list[int], work: list[int], replicas: int
) -> tuple[list[int], list[int]]:
    counts, busy = [0] * replicas, [0] * replicas
    for replica, cost in zip(chosen, work):
        counts[replica] += 1
        busy[replica] += cost
    return counts, busy


def _policy(
    name: str,
    run: _Run,
    arrivals: list[int],
    change_ns: int,
    replicas: int,
    percentiles: tuple[str, ...],
) -> dict[str, object]:
    counts, busy = _balance(run.chosen, run.work, replicas)
    phases = []
    split = bisect_right(arrivals, change_ns - 1)
    for phase, part in (("before", slice(0, split)), ("after", slice(split, None))):
        _require(run.waits[part], f"the {phase} phase has no request")
        counts_in, busy_in = _balance(run.chosen[part], run.work[part], replicas)
        phases.append(
            {
                "phase": phase,
                "requests": len(run.waits[part]),
                **_block(run.waits[part], run.sojourns[part], percentiles),
                "requests_per_replica": counts_in,
                "busy_ns": busy_in,
            }
        )
    return {
        "policy": name,
        **_block(run.waits, run.sojourns, percentiles),
        "max_in_replica": max(run.held) + 1,
        "requests_per_replica": counts,
        "busy_ns": busy,
        "phases": phases,
    }


def _row(
    config: DriftConfig,
    scenario: object,
    load: str,
    samples: list[int],
    services: list[int],
) -> dict[str, object]:
    before, after = tuple(scenario.before), tuple(scenario.after)
    fleet = after if _capacity(after) < _capacity(before) else before
    average = Fraction(sum(samples), len(samples))
    p = Fraction(load) * _capacity(fleet) * config.slot_ns / average
    _require(0 < p < 1, f"the load {load} of {scenario.name} needs p in (0, 1)")
    arrivals = _arrivals(config.seed, config.requests, config.slot_ns, p)
    change_ns = arrivals[config.change_request]
    n = len(before)

    def policy(name: str, alpha: Fraction | None) -> tuple[dict[str, object], _Run]:
        probe = config.probe_every if name == "probed-expected-delay" else None
        run = _run(arrivals, services, before, after, change_ns, name, alpha, probe)
        return _policy(name, run, arrivals, change_ns, n, config.percentiles), run

    reference = [policy(name, None)[0] for name in REFERENCE]
    learned = []
    for alpha in config.alphas:
        blocks = []
        for name in LEARNED:
            block, run = policy(name, Fraction(alpha))
            block["estimates_at_change_ns"] = run.at_change
            block["estimates_ns"] = run.known
            blocks.append(block)
        learned.append({"alpha": alpha, "policies": blocks})
    return {
        "scenario": scenario.name,
        "before": list(before),
        "after": list(after),
        "load": load,
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "change_ns": change_ns,
        "reference": reference,
        "learned": learned,
    }


def verify_report(
    report: object, source_payload: bytes, *, config: DriftConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except DispatchError as error:
        raise DriftVerificationError(f"the report config is not valid: {error}")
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
        raise DriftVerificationError(f"the source is not valid: {error}")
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
            "fleet": FLEET_RULE,
            "scenario": SCENARIO_RULE,
            "drift": DRIFT_RULE,
            "reference": {name: REFERENCE_RULES[name] for name in REFERENCE},
            "response": RESPONSE_RULE,
            "estimate": ESTIMATE_RULE,
            "learned": {name: LEARNED_RULES[name] for name in LEARNED},
            "phase": PHASE_RULE,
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
            _row(declared, scenario, load, samples, services)
            for scenario in declared.scenarios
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
