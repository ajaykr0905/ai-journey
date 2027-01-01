"""Check a priority classes report with code of its own.

The verifier does not call the builder. It reads the service samples and
draws the arrivals and the service times with the helpers of the dispatch
and latency tails verifiers, and it draws the class of each request itself.
It runs each policy with one loop of its own: it keeps a pointer into the
arrival-ordered indices of each class and a sorted list of free times. It
checks these invariants in each row:

- the FIFO run gives each request the wait of the classless central queue
  of the dispatch verifier,
- the counts and the work of the two classes add up to the ``all`` block,
- the conservation check of the row agrees with the tolerance.

Then it compares the canonical JSON bytes of the whole report and the seal.
"""

from __future__ import annotations

import json
from bisect import insort
from fractions import Fraction
from hashlib import sha256

from .arrivals_draws import DRAW_RULE
from .dispatch_draws import SAMPLE_RULE, DispatchError
from .dispatch_verify import _arrivals, _canonical, _central, _decimal, _draw, _rank
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples
from .priority_classes import CLASS_RULE
from .priority_config import PriorityConfig, parse_config
from .priority_conservation import CONSERVATION_RULE
from .priority_queue import POLICY_RULES, QUEUE_RULE
from .priority_report import EVIDENCE_BOUNDARY, KIND
from .speeds_fleet import FLEET_RULE

DIGEST_FIELD = "report_sha256"
INTERACTIVE, BATCH, ALL = "interactive", "batch", "all"
POLICIES = ("fifo", "strict", "weighted")


class PriorityVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PriorityVerificationError(message)


def _serve(
    arrivals: list[int],
    services: list[int],
    interactive: list[bool],
    servers: int,
    policy: str,
    weight: int | None,
) -> list[int]:
    """The wait of each request under one policy."""

    count = len(arrivals)
    order = {
        True: [i for i in range(count) if interactive[i]],
        False: [i for i in range(count) if not interactive[i]],
    }
    at = {True: 0, False: 0}
    free = [0] * servers
    credit = {True: 0, False: 0}
    waits = [0] * count

    def head(kind: bool, time: int) -> int | None:
        if at[kind] < len(order[kind]) and arrivals[order[kind][at[kind]]] <= time:
            return order[kind][at[kind]]
        return None

    for _ in range(count):
        time = free.pop(0)
        if head(True, time) is None and head(False, time) is None:
            upcoming = [
                arrivals[order[kind][at[kind]]]
                for kind in (True, False)
                if at[kind] < len(order[kind])
            ]
            time = max(time, min(upcoming))
        first, second = head(True, time), head(False, time)
        if second is None:
            kind = True
        elif first is None:
            kind = False
        elif policy == "fifo":
            kind = first < second
        elif policy == "strict":
            kind = True
        else:
            credit[True] += weight
            credit[False] += 1
            kind = credit[True] >= credit[False]
            credit[kind] -= weight + 1
        request = order[kind][at[kind]]
        at[kind] += 1
        waits[request] = time - arrivals[request]
        insort(free, time + services[request])
    return waits


def _group(
    name: str,
    found: list[int],
    waits: list[int],
    services: list[int],
    percentiles: tuple[str, ...],
) -> dict[str, object]:
    held = [waits[i] for i in found]
    spent = [waits[i] + services[i] for i in found]
    return {
        "class": name,
        "requests": len(found),
        "work_ns": sum(services[i] for i in found),
        "mean_wait_ns": _decimal(Fraction(sum(held), len(found)), 1),
        "mean_sojourn_ns": _decimal(Fraction(sum(spent), len(found)), 1),
        "waited": sum(1 for wait in held if wait > 0),
        "max_wait_ns": max(held),
        "percentiles": [
            {
                "percentile": item,
                "is_maximum": -(-Fraction(item) * len(found) // 100) == len(found),
                "wait_ns": _rank(held, item),
                "sojourn_ns": _rank(spent, item),
            }
            for item in percentiles
        ],
    }


def _row(
    config: PriorityConfig,
    load: str,
    share: int,
    samples: list[int],
    services: list[int],
) -> dict[str, object]:
    average = Fraction(sum(samples), len(samples))
    p = Fraction(load) * config.replicas * config.slot_ns / average
    _require(0 < p < 1, "the slot probability must be in (0, 1)")
    arrivals = _arrivals(config.seed, config.requests, config.slot_ns, p)
    interactive = [
        _draw(f"{config.seed}:class:{index}", 100) < share
        for index in range(config.requests)
    ]
    members = {
        INTERACTIVE: [i for i in range(config.requests) if interactive[i]],
        BATCH: [i for i in range(config.requests) if not interactive[i]],
        ALL: list(range(config.requests)),
    }
    plans = [("fifo", None), ("strict", None)]
    plans += [("weighted", weight) for weight in config.weights]
    blocks, weighted = [], []
    for policy, weight in plans:
        waits = _serve(arrivals, services, interactive, config.replicas, policy, weight)
        if policy == "fifo":
            central, _ = _central(arrivals, services, config.replicas)
            _require(waits == central, "fifo must be the classless central queue")
        groups = [
            _group(name, members[name], waits, services, config.percentiles)
            for name in (INTERACTIVE, BATCH, ALL)
        ]
        _require(
            groups[0]["requests"] + groups[1]["requests"] == groups[2]["requests"]
            and groups[0]["work_ns"] + groups[1]["work_ns"] == groups[2]["work_ns"],
            "the two classes must add up to all",
        )
        value = sum(
            (
                Fraction(sum(waits[i] for i in members[name]), len(members[name]))
                * sum(services[i] for i in members[name])
                for name in (INTERACTIVE, BATCH)
            ),
            Fraction(0),
        ) / sum(services)
        name = f"weighted-{weight}" if policy == "weighted" else policy
        weighted.append((name, value))
        blocks.append({"policy": name, "weight": weight, "classes": groups})
    values = [value for _, value in weighted]
    spread = (max(values) - min(values)) / values[0]
    return {
        "load": load,
        "share": share,
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "interactive_requests": sum(interactive),
        "policies": blocks,
        "conservation": {
            "weighted_mean_wait_ns": [
                {"policy": name, "value": _decimal(value, 1)}
                for name, value in weighted
            ],
            "relative_spread": _decimal(spread, 4),
            "tolerance": _decimal(Fraction(config.tolerance), 4),
            "holds": spread <= Fraction(config.tolerance),
        },
    }


def verify_report(
    report: object, source_payload: bytes, *, config: PriorityConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except DispatchError as error:
        raise PriorityVerificationError(f"the report config is not valid: {error}")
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
        raise PriorityVerificationError(f"the source is not valid: {error}")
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
            "class": CLASS_RULE,
            "queue": QUEUE_RULE,
            "policies": {name: POLICY_RULES[name] for name in POLICIES},
            "conservation": CONSERVATION_RULE,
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
            _row(declared, load, share, samples, services)
            for load in declared.loads
            for share in declared.shares
        ],
    }
    seal = sha256(_canonical(expected)).hexdigest()
    _require(report.get(DIGEST_FIELD) == seal, "the report seal does not match")
    expected[DIGEST_FIELD] = seal
    _require(
        _canonical(report) == _canonical(expected),
        "the report does not match its rebuild",
    )
    rows = expected["rows"]
    return {
        "report_sha256": seal,
        "rows": len(rows),
        "requests": declared.requests,
        "shares": len(declared.shares),
        "policies": len(rows[0]["policies"]),
        "conserved": sum(1 for row in rows if row["conservation"]["holds"]),
    }
