"""Check a replica speeds report with code of its own.

The verifier does not call the builder. It reads the service samples with
the request rebuild of the latency tails verifier, which runs the Day 87
verifier first. It makes each SHA-256 draw with the helpers of the
dispatch verifier, and it runs each policy with its own code. The replica
counts use a binary search over the finish times of each replica. The
weights come from a running least common multiple, and the weighted random
choice walks the running sum of the weights. The split model uses its own
formulas in exact fractions. It compares the canonical JSON bytes of the
whole report and the seal.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
from math import gcd

from .arrivals_draws import DRAW_RULE
from .dispatch_draws import CHOICE_RULE, SAMPLE_RULE, DispatchError
from .dispatch_verify import _arrivals, _canonical, _decimal, _draw, _place, _rank
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples
from .speeds_config import SpeedsConfig, parse_config
from .speeds_fleet import FLEET_RULE
from .speeds_model import MODEL_RULE
from .speeds_replicas import POLICY_RULES, SPEEDS_RULE
from .speeds_report import EVIDENCE_BOUNDARY, KIND

DIGEST_FIELD = "report_sha256"
ORDER = (
    "random",
    "round-robin",
    "weighted-random",
    "weighted-round-robin",
    "shortest-queue",
    "shortest-expected-delay",
    "least-work",
    "earliest-finish",
)


class SpeedsVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpeedsVerificationError(message)


def _weights(fleet: tuple[int, ...]) -> list[int]:
    common = 1
    for factor in fleet:
        common = common * factor // gcd(common, factor)
    return [common // factor for factor in fleet]


class _Policy:
    def __init__(self, name: str, seed: int, fleet: tuple[int, ...]) -> None:
        self.name = name
        self.seed = seed
        self.fleet = fleet
        self.weights = _weights(fleet)
        self.total = sum(self.weights)
        self.current = [0] * len(fleet)

    def replica(
        self, index: int, service: int, counts: list[int], left: list[int]
    ) -> int:
        n = len(self.fleet)
        if self.name == "random":
            return _draw(f"{self.seed}:replica:{index}:0", n)
        if self.name == "round-robin":
            return index % n
        if self.name == "weighted-random":
            draw = _draw(f"{self.seed}:replica:{index}:0", self.total)
            running = 0
            for replica, weight in enumerate(self.weights):
                running += weight
                if draw < running:
                    return replica
        if self.name == "weighted-round-robin":
            best = 0
            for replica in range(n):
                self.current[replica] += self.weights[replica]
                if self.current[replica] > self.current[best]:
                    best = replica
            self.current[best] -= self.total
            return best
        if self.name == "shortest-queue":
            key = counts
        elif self.name == "shortest-expected-delay":
            key = [(counts[r] + 1) * self.fleet[r] for r in range(n)]
        elif self.name == "least-work":
            key = left
        else:
            key = [left[r] + service * self.fleet[r] for r in range(n)]
        return min(range(n), key=lambda replica: (key[replica], replica))


def _run(
    arrivals: list[int],
    services: list[int],
    fleet: tuple[int, ...],
    name: str,
    seed: int,
) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    policy = _Policy(name, seed, fleet)
    done: list[list[int]] = [[] for _ in fleet]
    waits, sojourns, held, chosen, busy = [], [], [], [], [0] * len(fleet)
    for index, (arrival, service) in enumerate(zip(arrivals, services)):
        counts = [len(times) - bisect_right(times, arrival) for times in done]
        left = [max(0, times[-1] - arrival) if times else 0 for times in done]
        replica = policy.replica(index, service, counts, left)
        cost = service * fleet[replica]
        start = arrival + left[replica]
        waits.append(start - arrival)
        sojourns.append(start - arrival + cost)
        held.append(counts[replica])
        chosen.append(replica)
        busy[replica] += cost
        done[replica].append(start + cost)
    return waits, sojourns, held, chosen, busy


def _block(
    waits: list[int], sojourns: list[int], percentiles: tuple[str, ...]
) -> dict[str, object]:
    return {
        "mean_wait_ns": _decimal(Fraction(sum(waits), len(waits)), 1),
        "mean_sojourn_ns": _decimal(Fraction(sum(sojourns), len(sojourns)), 1),
        "waited": sum(1 for wait in waits if wait),
        "percentiles": [
            {
                "percentile": item,
                "is_maximum": _place(waits, item) == len(waits),
                "wait_ns": _rank(waits, item),
                "sojourn_ns": _rank(sojourns, item),
            }
            for item in percentiles
        ],
    }


def _model(
    p: Fraction, slot_ns: int, samples: list[int], fleet: tuple[int, ...]
) -> dict[str, object]:
    average = Fraction(sum(samples), len(samples))
    second = Fraction(sum(value * value for value in samples), len(samples))
    total = sum(Fraction(1, factor) for factor in fleet)
    model = {}
    for split in ("equal", "weighted"):
        if split == "equal":
            shares = [Fraction(1, len(fleet))] * len(fleet)
        else:
            shares = [1 / (factor * total) for factor in fleet]
        loads, mean = [], Fraction(0)
        for share, factor in zip(shares, fleet):
            rate = share * p / slot_ns
            load = rate * factor * average
            loads.append(load)
            if mean is not None and load < 1:
                mean += share * rate * factor * factor * second / (2 * (1 - load))
            else:
                mean = None
        model[split] = {
            "replica_loads": [_decimal(load, 6) for load in loads],
            "mean_wait_ns": None if mean is None else _decimal(mean, 1),
        }
    return model


def _row(
    config: SpeedsConfig,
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
    policies, best, least = [], None, None
    for name in ORDER:
        waits, sojourns, held, chosen, busy = _run(
            arrivals, services, fleet, name, config.seed
        )
        policies.append(
            {
                "policy": name,
                **_block(waits, sojourns, config.percentiles),
                "max_in_replica": max(held) + 1,
                "requests_per_replica": [chosen.count(r) for r in range(len(fleet))],
                "busy_ns": busy,
            }
        )
        if least is None or sum(sojourns) < least:
            best, least = name, sum(sojourns)
    return {
        "fleet": list(fleet),
        "capacity": f"{total.numerator}/{total.denominator}",
        "weights": _weights(fleet),
        "load": load,
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "model": _model(p, config.slot_ns, samples, fleet),
        "policies": policies,
        "least_mean_sojourn": best,
    }


def verify_report(
    report: object, source_payload: bytes, *, config: SpeedsConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except DispatchError as error:
        raise SpeedsVerificationError(f"the report config is not valid: {error}")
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
        raise SpeedsVerificationError(f"the source is not valid: {error}")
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
            "policies": dict(POLICY_RULES),
            "model": MODEL_RULE,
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
        "policies": len(ORDER),
        "unstable_equal_splits": sum(
            row["model"]["equal"]["mean_wait_ns"] is None for row in expected["rows"]
        ),
    }
