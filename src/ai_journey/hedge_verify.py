"""Check a hedged requests report with code of its own.

The verifier does not call the builder. It reads the service samples and
draws the arrivals, the service times and the copy times with the helpers
of the dispatch and latency tails verifiers. It runs each fleet with one
loop of its own: at each step it takes the next time, serves every finish
of that time by replica, then every arrival and every hedge check of that
time by request. It keeps the copies of each replica in one list, with the
copy in service first. Then it checks the invariants of each block and
compares the canonical JSON bytes of the whole report and the seal.
"""

from __future__ import annotations

import json
from fractions import Fraction
from hashlib import sha256

from .arrivals_draws import DRAW_RULE
from .dispatch_draws import SAMPLE_RULE, DispatchError
from .dispatch_verify import _arrivals, _canonical, _decimal, _draw, _rank
from .hedge_config import HedgeConfig, parse_config
from .hedge_delays import COPY_RULE, DELAY_RULE
from .hedge_replicas import HEDGE_RULE, MODE_RULES
from .hedge_report import EVIDENCE_BOUNDARY, KIND
from .hedge_work import WORK_RULE
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples
from .speeds_fleet import FLEET_RULE
from .speeds_verify import _block, _weights

DIGEST_FIELD = "report_sha256"


class HedgeVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise HedgeVerificationError(message)


class _Result:
    def __init__(self, count: int, replicas: int) -> None:
        self.waits = [0] * count
        self.sojourns: list[int | None] = [None] * count
        self.hedged = 0
        self.wins = 0
        self.busy = [0] * replicas
        self.wasted = 0


def _simulate(
    arrivals: list[int],
    services: list[int],
    copies: list[int],
    fleet: tuple[int, ...],
    seed: int,
    delay: int | None,
    cancel: bool,
) -> _Result:
    n, count = len(fleet), len(arrivals)
    weights = _weights(fleet)
    total = sum(weights)
    found = _Result(count, n)
    # Each replica: a list of [request, copy, work, start or None]; the
    # first item is in service when its start is not None.
    lines: list[list[list[int | None]]] = [[] for _ in range(n)]
    primary = [0] * count
    next_arrival, next_check = 0, 0

    def begin(r: int, now: int) -> None:
        if lines[r] and lines[r][0][3] is None:
            lines[r][0][3] = now

    def end_of(r: int) -> int | None:
        if not lines[r] or lines[r][0][3] is None:
            return None
        return lines[r][0][3] + lines[r][0][2]

    while True:
        times = [t for t in (end_of(r) for r in range(n)) if t is not None]
        if next_arrival < count:
            times.append(arrivals[next_arrival])
        if delay is not None and next_check < count:
            times.append(arrivals[next_check] + delay)
        if not times:
            break
        now = min(times)
        for r in range(n):
            if end_of(r) != now:
                continue
            request, copy, work, began = lines[r].pop(0)
            found.busy[r] += work
            if found.sojourns[request] is not None:
                found.wasted += work
            else:
                found.sojourns[request] = now - arrivals[request]
                found.waits[request] = began - arrivals[request]
                found.wins += copy
                if cancel:
                    for other in range(n):
                        for place, item in enumerate(lines[other]):
                            if item[0] == request and item[1] != copy:
                                if item[3] is not None:
                                    found.busy[other] += now - item[3]
                                    found.wasted += now - item[3]
                                del lines[other][place]
                                begin(other, now)
                                break
            begin(r, now)
        while next_arrival < count and arrivals[next_arrival] == now:
            i = next_arrival
            u = _draw(f"{seed}:replica:{i}:0", total)
            r, reach = 0, weights[0]
            while u >= reach:
                r += 1
                reach += weights[r]
            primary[i] = r
            lines[r].append([i, 0, services[i] * fleet[r], None])
            begin(r, now)
            next_arrival += 1
        while (
            delay is not None
            and next_check < next_arrival
            and arrivals[next_check] + delay == now
        ):
            i = next_check
            next_check += 1
            if found.sojourns[i] is not None:
                continue

            def left(r: int) -> int:
                return sum(
                    item[2] - (0 if item[3] is None else now - item[3])
                    for item in lines[r]
                )

            target = min(
                (r for r in range(n) if r != primary[i]), key=lambda r: (left(r), r)
            )
            found.hedged += 1
            lines[target].append([i, 1, copies[i] * fleet[target], None])
            begin(target, now)
    _require(all(value is not None for value in found.sojourns), "a lost request")
    return found


def _signed(value: Fraction, places: int) -> str:
    return ("-" if value < 0 else "") + _decimal(abs(value), places)


def _work(found: _Result, baseline: int, count: int) -> dict[str, object]:
    busy = sum(found.busy)
    return {
        "hedged": found.hedged,
        "hedge_rate": _decimal(Fraction(found.hedged, count), 3),
        "copy_wins": found.wins,
        "busy_ns": found.busy,
        "busy_total_ns": busy,
        "wasted_ns": found.wasted,
        "extra_work": _signed(Fraction(busy, baseline) - 1, 4),
    }


def _row(
    config: HedgeConfig,
    fleet: tuple[int, ...],
    load: str,
    samples: list[int],
    services: list[int],
    copies: list[int],
) -> dict[str, object]:
    capacity = sum((Fraction(1, factor) for factor in fleet), Fraction(0))
    average = Fraction(sum(samples), len(samples))
    p = Fraction(load) * capacity * config.slot_ns / average
    _require(0 < p < 1, f"the load {load} of {list(fleet)} needs p in (0, 1)")
    arrivals = _arrivals(config.seed, config.requests, config.slot_ns, p)

    def run(delay: int | None, cancel: bool) -> _Result:
        return _simulate(arrivals, services, copies, fleet, config.seed, delay, cancel)

    base = run(None, True)
    base_busy = sum(base.busy)
    delays = [
        {"delay": item, "delay_ns": _rank(base.sojourns, item)}
        for item in config.delays
    ]
    hedged = []
    for delay in delays:
        for mode in config.modes:
            found = run(delay["delay_ns"], mode == "cancel")
            work = _work(found, base_busy, config.requests)
            _require(found.wins <= found.hedged, "more copy wins than copies")
            _require(found.wasted < sum(found.busy), "the wasted work is too large")
            _require(
                mode == "cancel" or sum(found.busy) >= base_busy,
                "a run with no cancel did less work than no hedge",
            )
            hedged.append(
                {
                    "delay": delay["delay"],
                    "delay_ns": delay["delay_ns"],
                    "mode": mode,
                    **_block(found.waits, found.sojourns, config.percentiles),
                    **work,
                }
            )
    return {
        "fleet": list(fleet),
        "load": load,
        "capacity": f"{capacity.numerator}/{capacity.denominator}",
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "baseline": {
            "delay": "none",
            **_block(base.waits, base.sojourns, config.percentiles),
            "busy_ns": base.busy,
            "busy_total_ns": base_busy,
        },
        "delays": delays,
        "hedged": hedged,
    }


def verify_report(
    report: object, source_payload: bytes, *, config: HedgeConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except DispatchError as error:
        raise HedgeVerificationError(f"the report config is not valid: {error}")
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
        raise HedgeVerificationError(f"the source is not valid: {error}")
    _require(declared.side in pooled, f"the source has no side {declared.side!r}")
    samples = pooled[declared.side][declared.metric]

    def drawn(key: str) -> list[int]:
        return [
            samples[_draw(f"{declared.seed}:{key}:{index}", len(samples))]
            for index in range(declared.requests)
        ]

    services, copies = drawn("service"), drawn("hedge")
    expected = {
        "schema_version": 1,
        "kind": KIND,
        "config": declared.to_mapping(),
        "config_sha256": declared.config_sha256,
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
        "rules": {
            "arrivals": DRAW_RULE,
            "service": SAMPLE_RULE,
            "copy": COPY_RULE,
            "fleet": FLEET_RULE,
            "delay": DELAY_RULE,
            "hedge": HEDGE_RULE,
            "modes": {mode: MODE_RULES[mode] for mode in declared.modes},
            "work": WORK_RULE,
            "percentile": NEAREST_RANK_RULE,
        },
        "service": {
            "samples": len(samples),
            "sample_mean_ns": _decimal(Fraction(sum(samples), len(samples)), 1),
            "drawn_mean_ns": _decimal(Fraction(sum(services), len(services)), 1),
            "copy_mean_ns": _decimal(Fraction(sum(copies), len(copies)), 1),
            "percentiles": [
                {"percentile": item, "service_ns": _rank(services, item)}
                for item in declared.percentiles
            ],
        },
        "rows": [
            _row(declared, fleet, load, samples, services, copies)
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
        "delays": len(declared.delays),
        "modes": len(declared.modes),
    }
