"""Check an open-loop arrivals report with code of its own.

The verifier does not call the builder. It reads the service samples with
the request rebuild of the latency tails verifier, which runs the Day 87
verifier first. Then it draws the slot arrivals, runs the queue, ranks the
samples and writes each decimal with its own code. It compares the
canonical JSON bytes of the whole report and the seal.
"""

from __future__ import annotations

import json
from fractions import Fraction
from hashlib import sha256
from math import ceil

from .arrivals_closed import CLOSED_RULE, CONNECTIONS, CONNECTIONS_RULE, FIXED_RULE
from .arrivals_config import ArrivalsConfig, parse_config
from .arrivals_draws import DRAW_RULE, ArrivalsError
from .arrivals_load import LOAD_RULE
from .arrivals_queue import QUEUE_RULE
from .arrivals_report import EVIDENCE_BOUNDARY, KIND, SERVICE_RULE
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples

DIGEST_FIELD = "report_sha256"


class ArrivalsVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArrivalsVerificationError(message)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _decimal(value: Fraction, places: int) -> str:
    scaled = value * 10**places
    whole = scaled.numerator // scaled.denominator
    rest = scaled - whole
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole % 2):
        whole += 1
    digits = str(whole).rjust(places + 1, "0")
    return f"{digits[:-places]}.{digits[-places:]}"


def _rank(values: list[int], percentile: str) -> int:
    ordered = sorted(values)
    return ordered[ceil(Fraction(percentile) * len(ordered) / 100) - 1]


def _arrivals(seed: int, count: int, slot_ns: int, p: Fraction) -> list[int]:
    limit = p.numerator * 2**64
    times, slot = [], 0
    while len(times) < count:
        digest = sha256(f"{seed}:arrival:{slot}".encode("ascii")).digest()
        if int.from_bytes(digest[:8], "big") * p.denominator < limit:
            times.append(slot * slot_ns)
        slot += 1
        _require(slot <= 10_000_000, "too many slots")
    return times


def _row(config: ArrivalsConfig, load: str, services: list[int]) -> dict[str, object]:
    count = len(services)
    tail = config.percentiles[-1]
    mean = Fraction(sum(services), count)
    rho = Fraction(load)
    p = rho * config.slot_ns / mean
    _require(0 < p < 1, f"the load {load} needs a slot probability in (0, 1)")
    arrivals = _arrivals(config.seed, count, config.slot_ns, p)
    waits, sojourns, finishes = [], [], []
    free = 0
    for arrival, service in zip(arrivals, services):
        start = max(arrival, free) if finishes else arrival
        free = start + service
        waits.append(start - arrival)
        sojourns.append(start - arrival + service)
        finishes.append(free)
    deepest = max(
        sum(1 for finish in finishes[:index] if finish > arrival)
        for index, arrival in enumerate(arrivals)
    )
    if rho < 1:
        second = Fraction(sum(value * value for value in services), count)
        pk = _decimal(p / config.slot_ns * second / (2 * (1 - rho)), 1)
    else:
        pk = None
    return {
        "load": load,
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "mean_service_ns": _decimal(mean, 1),
        "mean_wait_ns": _decimal(Fraction(sum(waits), count), 1),
        "pk_mean_wait_ns": pk,
        "steady_state": rho < 1,
        "waited": sum(1 for wait in waits if wait),
        "max_in_system": deepest + 1,
        "busy_fraction": _decimal(
            Fraction(sum(services), finishes[-1] - arrivals[0]), 6
        ),
        "percentiles": [
            {
                "percentile": item,
                "is_maximum": ceil(Fraction(item) * count / 100) == count,
                "service_ns": _rank(services, item),
                "wait_ns": _rank(waits, item),
                "sojourn_ns": _rank(sojourns, item),
            }
            for item in config.percentiles
        ],
        # A sender that waits for each response sends at the queue start, so
        # its send lag is the queue wait. It records the service time only.
        "closed_loop": {
            "delayed_sends": sum(1 for wait in waits if wait),
            "max_send_lag_ns": max(waits),
            "sent_by_schedule_end": sum(
                1
                for arrival, wait in zip(arrivals, waits)
                if arrival + wait <= arrivals[-1]
            ),
            "percentiles": [
                {
                    "percentile": item,
                    "recorded_ns": _rank(services, item),
                    "corrected_ns": _rank(sojourns, item),
                    "hidden_ns": _rank(sojourns, item) - _rank(services, item),
                }
                for item in config.percentiles
            ],
        },
        "connections": [
            _connections(arrivals, services, finishes, sojourns, count, tail)
            for count in CONNECTIONS
        ],
    }


def _connections(
    arrivals: list[int],
    services: list[int],
    finishes: list[int],
    sojourns: list[int],
    count: int,
    percentile: str,
) -> dict[str, object]:
    # The server finishes in send order, so the first connection to be free
    # is the one of the request ``count`` places before. The finish times do
    # not depend on the connection count.
    sends = [
        arrival if index < count else max(arrival, finishes[index - count])
        for index, arrival in enumerate(arrivals)
    ]
    recorded = [finish - send for send, finish in zip(sends, finishes)]
    return {
        "connections": count,
        "delayed_sends": sum(
            1 for send, arrival in zip(sends, arrivals) if send > arrival
        ),
        "percentile": percentile,
        "recorded_ns": _rank(recorded, percentile),
        "hidden_ns": _rank(sojourns, percentile) - _rank(recorded, percentile),
    }


def _fixed(services: list[int], count: int, percentile: str) -> dict[str, object]:
    # The server is busy from time 0, so request i finishes at the sum of the
    # first i + 1 service times. Its connection sent it when the request
    # ``count`` places before finished.
    done = [0]
    for service in services:
        done.append(done[-1] + service)
    latencies = [
        done[index + 1] - done[max(0, index + 1 - count)]
        for index in range(len(services))
    ]
    return {
        "connections": count,
        "requests_per_s": _decimal(Fraction(len(services) * 10**9, done[-1]), 3),
        "mean_latency_ns": _decimal(Fraction(sum(latencies), len(services)), 1),
        "percentile": percentile,
        "latency_ns": _rank(latencies, percentile),
    }


def verify_report(
    report: object, source_payload: bytes, *, config: ArrivalsConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except ArrivalsError as error:
        raise ArrivalsVerificationError(f"the report config is not valid: {error}")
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
        raise ArrivalsVerificationError(f"the source is not valid: {error}")
    _require(declared.side in pooled, f"the source has no side {declared.side!r}")
    samples = pooled[declared.side][declared.metric]
    services = [samples[index % len(samples)] for index in range(declared.requests)]
    expected = {
        "schema_version": 1,
        "kind": KIND,
        "config": declared.to_mapping(),
        "config_sha256": declared.config_sha256,
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
        "rules": {
            "arrivals": DRAW_RULE,
            "queue": QUEUE_RULE,
            "load": LOAD_RULE,
            "service": SERVICE_RULE,
            "percentile": NEAREST_RANK_RULE,
            "closed_loop": CLOSED_RULE,
            "connections": CONNECTIONS_RULE,
            "fixed_concurrency": FIXED_RULE,
        },
        "loads": [_row(declared, load, services) for load in declared.loads],
        "fixed_concurrency": [
            _fixed(services, count, declared.percentiles[-1]) for count in CONNECTIONS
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
        "loads": len(expected["loads"]),
        "requests": declared.requests,
        "steady_loads": sum(row["steady_state"] for row in expected["loads"]),
    }
