"""Check a load shedding report with code of its own.

The verifier does not call the builder. It reads the service samples and
draws the arrivals and the service times with the helpers of the dispatch
and latency tails verifiers. It computes the slot probability itself. It
runs each policy with one loop of its own: it counts the requests at a
replica and in the fleet with a bisection of the sorted finish times, and
it keeps the backlog of each replica as the finish of its last admitted
request. It computes each block, rebuilds the whole report and compares
its canonical JSON bytes and the seal.

Before the bytes, it checks the invariants of each row with
``check_invariants``: each request is admitted or rejected, the phases
add up to the run, admit-all rejects nothing, a bounded queue keeps each
sojourn at most ``B * max(S)``, and the wait limit keeps each sojourn at
most ``D - mean(S) + max(S)``.
"""

from __future__ import annotations

import json
from bisect import bisect_right, insort
from fractions import Fraction
from hashlib import sha256

from .arrivals_draws import DRAW_RULE
from .dispatch_draws import SAMPLE_RULE, DispatchError
from .dispatch_verify import _arrivals, _canonical, _decimal, _draw, _rank
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples
from .shed_config import ShedConfig, parse_config
from .shed_phases import GOODPUT_RULE, PHASE_RULE
from .shed_replicas import POLICY_RULES, SHED_RULE
from .shed_report import EVIDENCE_BOUNDARY, KIND
from .shed_schedule import LOAD_RULE

DIGEST_FIELD = "report_sha256"
ORDER = ("admit-all", "bounded-queue", "global-limit", "wait-limit")


class ShedVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ShedVerificationError(message)


def _run(
    arrivals: list[int],
    services: list[int],
    n: int,
    name: str,
    limit: int | None,
    average: Fraction,
) -> list[tuple[int, int] | None]:
    """The (start, finish) of each admitted request, or None if rejected."""

    done: list[list[int]] = [[] for _ in range(n)]
    fleet: list[int] = []
    found: list[tuple[int, int] | None] = []
    for index, (arrival, service) in enumerate(zip(arrivals, services)):
        replica = index % n
        mine = done[replica]
        held = len(mine) - bisect_right(mine, arrival)
        total = len(fleet) - bisect_right(fleet, arrival)
        last = mine[-1] if mine else 0
        if name == "bounded-queue":
            keep = held < limit
        elif name == "global-limit":
            keep = total < limit
        elif name == "wait-limit":
            keep = max(0, last - arrival) + average <= limit
        else:
            keep = True
        if not keep:
            found.append(None)
            continue
        start = max(arrival, last)
        mine.append(start + service)
        insort(fleet, start + service)
        found.append((start, start + service))
    return found


def _admitted(
    arrivals: list[int],
    times: list[tuple[int, int] | None],
    part: range,
    percentiles: tuple[str, ...],
) -> dict[str, object]:
    kept = [index for index in part if times[index] is not None]
    _require(bool(kept), "a block has no admitted request")
    waits = [times[index][0] - arrivals[index] for index in kept]
    sojourns = [times[index][1] - arrivals[index] for index in kept]
    return {
        "requests": len(part),
        "admitted": len(kept),
        "rejected": len(part) - len(kept),
        "mean_wait_ns": _decimal(Fraction(sum(waits), len(kept)), 1),
        "mean_sojourn_ns": _decimal(Fraction(sum(sojourns), len(kept)), 1),
        "percentiles": [
            {"percentile": item, "sojourn_ns": _rank(sojourns, item)}
            for item in percentiles
        ],
        "max_sojourn_ns": max(sojourns),
    }


def _policy(
    config: ShedConfig,
    name: str,
    limit: int | None,
    arrivals: list[int],
    times: list[tuple[int, int] | None],
) -> dict[str, object]:
    count = len(arrivals)
    whole = _admitted(arrivals, times, range(count), config.percentiles)
    good = sum(
        1
        for arrival, item in zip(arrivals, times)
        if item is not None and item[1] - arrival <= config.slo_ns
    )
    end = max([arrivals[-1]] + [item[1] for item in times if item is not None])
    span = end - arrivals[0]
    half = count // 2
    return {
        "policy": name,
        "limit": limit,
        **whole,
        "reject_rate": _decimal(Fraction(whole["rejected"], count), 4),
        "within_slo": good,
        "span_ns": span,
        "goodput_per_s": _decimal(Fraction(good * 10**9, span), 1),
        "phases": [
            {"phase": phase, **_admitted(arrivals, times, part, config.percentiles)}
            for phase, part in (("early", range(half)), ("late", range(half, count)))
        ],
    }


def _row(
    config: ShedConfig, load: str, samples: list[int], services: list[int]
) -> dict[str, object]:
    average = Fraction(sum(samples), len(samples))
    p = Fraction(load) * config.replicas * config.slot_ns / average
    _require(0 < p < 1, f"the load {load} needs p in (0, 1)")
    arrivals = _arrivals(config.seed, config.requests, config.slot_ns, p)
    specs = (
        [("admit-all", None)]
        + [("bounded-queue", bound) for bound in config.queue_bounds]
        + [("global-limit", limit) for limit in config.global_limits]
        + [("wait-limit", config.slo_ns)]
    )
    policies = []
    for name, limit in specs:
        times = _run(arrivals, services, config.replicas, name, limit, average)
        policies.append(_policy(config, name, limit, arrivals, times))
    return {
        "load": load,
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "policies": policies,
    }


def check_invariants(
    rows: list[dict[str, object]],
    requests: int,
    slo_ns: int,
    longest: int,
    average: Fraction,
) -> None:
    """Check the counts and the sojourn bounds of each policy block."""

    for row in rows:
        for item in row["policies"]:
            name, limit = item["policy"], item["limit"]
            label = f"{name} {limit} at load {row['load']}"
            _require(
                item["admitted"] + item["rejected"] == requests == item["requests"],
                f"{label}: each request must be admitted or rejected",
            )
            _require(
                sum(phase["admitted"] for phase in item["phases"]) == item["admitted"],
                f"{label}: the phases must add up to the run",
            )
            _require(
                item["within_slo"] <= item["admitted"],
                f"{label}: more requests within the SLO than admitted",
            )
            if name == "admit-all":
                _require(item["rejected"] == 0, f"{label}: admit-all rejected")
            if name == "bounded-queue":
                _require(
                    item["max_sojourn_ns"] <= limit * longest,
                    f"{label}: a sojourn passes B * max(S)",
                )
            if name == "wait-limit":
                _require(
                    item["max_sojourn_ns"] <= slo_ns - average + longest,
                    f"{label}: a sojourn passes D - mean(S) + max(S)",
                )


def verify_report(
    report: object, source_payload: bytes, *, config: ShedConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except DispatchError as error:
        raise ShedVerificationError(f"the report config is not valid: {error}")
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
        raise ShedVerificationError(f"the source is not valid: {error}")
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
            "load": LOAD_RULE,
            "shed": SHED_RULE,
            "policies": {name: POLICY_RULES[name] for name in ORDER},
            "goodput": GOODPUT_RULE,
            "phase": PHASE_RULE,
            "percentile": NEAREST_RANK_RULE,
        },
        "service": {
            "samples": len(samples),
            "sample_mean_ns": _decimal(Fraction(sum(samples), len(samples)), 1),
            "sample_max_ns": max(samples),
            "drawn_mean_ns": _decimal(Fraction(sum(services), len(services)), 1),
            "percentiles": [
                {"percentile": item, "service_ns": _rank(services, item)}
                for item in declared.percentiles
            ],
        },
        "rows": [_row(declared, load, samples, services) for load in declared.loads],
    }
    check_invariants(
        expected["rows"],
        declared.requests,
        declared.slo_ns,
        max(samples),
        Fraction(sum(samples), len(samples)),
    )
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
        "replicas": declared.replicas,
        "policies": len(expected["rows"][0]["policies"]),
    }
