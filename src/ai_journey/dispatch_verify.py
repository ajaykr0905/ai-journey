"""Check a replica dispatch report with code of its own.

The verifier does not call the builder. It reads the service samples with
the request rebuild of the latency tails verifier, which runs the Day 87
verifier first. Then it makes each SHA-256 draw, runs each policy and the
central queue, writes Erlang C as a direct sum and writes each decimal with
its own code. The replica counts use a binary search over the finish times
of each replica, and the central queue keeps a sorted list of free times.
The stale board moves one pointer for each replica over its finish times,
because the read times only increase. It compares the canonical JSON
bytes of the whole report and the seal.
"""

from __future__ import annotations

import json
from bisect import bisect_right, insort
from fractions import Fraction
from hashlib import sha256
from math import ceil, factorial

from .arrivals_draws import DRAW_RULE
from .dispatch_central import CENTRAL_RULE
from .dispatch_config import DispatchConfig, parse_config
from .dispatch_draws import CHOICE_RULE, SAMPLE_RULE, DispatchError
from .dispatch_load import MODEL_RULE
from .dispatch_replicas import DISPATCH_RULE, POLICY_RULES
from .dispatch_report import EVIDENCE_BOUNDARY, KIND
from .dispatch_stale import BOARD_RULE, STALE_POLICY_RULES
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples

DIGEST_FIELD = "report_sha256"
ORDER = ("random", "round-robin", "shortest-queue", "two-choices", "least-work")
STALE_ORDER = (
    "stale-shortest-queue",
    "stale-two-choices",
    "stale-least-work",
    "counted-shortest-queue",
    "counted-two-choices",
)


class DispatchVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DispatchVerificationError(message)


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


def _place(values: list[int], percentile: str) -> int:
    return ceil(Fraction(percentile) * len(values) / 100)


def _rank(values: list[int], percentile: str) -> int:
    return sorted(values)[_place(values, percentile) - 1]


def _draw(prefix: str, count: int) -> int:
    limit = 2**64 - 2**64 % count
    for attempt in range(64):
        digest = sha256(f"{prefix}:{attempt}".encode("ascii")).digest()
        if int.from_bytes(digest[:8], "big") < limit:
            return int.from_bytes(digest[:8], "big") % count
    raise DispatchVerificationError("no kept draw in 64 attempts")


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


def _replica(
    policy: str, seed: int, index: int, counts: list[int], work: list[int]
) -> int:
    n = len(counts)
    if policy == "random":
        return _draw(f"{seed}:replica:{index}:0", n)
    if policy == "round-robin":
        return index % n
    if policy == "shortest-queue":
        return min(range(n), key=lambda replica: (counts[replica], replica))
    if policy == "least-work":
        return min(range(n), key=lambda replica: (work[replica], replica))
    first = _draw(f"{seed}:replica:{index}:0", n)
    if n == 1:
        return first
    second = _draw(f"{seed}:replica:{index}:1", n - 1)
    second += 1 if second >= first else 0
    return second if counts[second] < counts[first] else first


def _dispatch(
    arrivals: list[int], services: list[int], n: int, policy: str, seed: int
) -> tuple[list[int], list[int], list[int]]:
    done: list[list[int]] = [[] for _ in range(n)]
    waits, held, chosen = [], [], []
    for index, (arrival, service) in enumerate(zip(arrivals, services)):
        counts = [len(times) - bisect_right(times, arrival) for times in done]
        work = [max(0, times[-1] - arrival) if times else 0 for times in done]
        replica = _replica(policy, seed, index, counts, work)
        start = max(arrival, done[replica][-1]) if done[replica] else arrival
        waits.append(start - arrival)
        held.append(counts[replica])
        chosen.append(replica)
        done[replica].append(start + service)
    return waits, held, chosen


def _stale_replica(
    policy: str,
    seed: int,
    index: int,
    board: list[int],
    work: list[int],
    sent: list[int],
) -> int:
    n = len(board)
    if policy == "stale-least-work":
        return min(range(n), key=lambda replica: (work[replica], replica))
    shown = board
    if policy.startswith("counted-"):
        shown = [board[replica] + sent[replica] for replica in range(n)]
    if policy.endswith("shortest-queue"):
        return min(range(n), key=lambda replica: (shown[replica], replica))
    first = _draw(f"{seed}:replica:{index}:0", n)
    if n == 1:
        return first
    second = _draw(f"{seed}:replica:{index}:1", n - 1)
    second += 1 if second >= first else 0
    return second if shown[second] < shown[first] else first


def _stale(
    arrivals: list[int],
    services: list[int],
    n: int,
    policy: str,
    refresh: int,
    seed: int,
) -> tuple[list[int], list[int], int]:
    done: list[list[int]] = [[] for _ in range(n)]
    gone = [0] * n
    read = -1
    board, work, sent = [0] * n, [0] * n, [0] * n
    waits, held, herds = [], [], {}
    for index, (arrival, service) in enumerate(zip(arrivals, services)):
        period = arrival // refresh
        if period != read:
            read = period
            at = period * refresh
            for replica, times in enumerate(done):
                while gone[replica] < len(times) and times[gone[replica]] <= at:
                    gone[replica] += 1
            board = [len(times) - gone[replica] for replica, times in enumerate(done)]
            work = [max(0, times[-1] - at) if times else 0 for times in done]
            sent = [0] * n
        replica = _stale_replica(policy, seed, index, board, work, sent)
        sent[replica] += 1
        herds[(period, replica)] = herds.get((period, replica), 0) + 1
        times = done[replica]
        start = max(arrival, times[-1]) if times else arrival
        waits.append(start - arrival)
        held.append(len(times) - bisect_right(times, arrival))
        times.append(start + service)
    return waits, held, max(herds.values())


def _central(
    arrivals: list[int], services: list[int], n: int
) -> tuple[list[int], list[int]]:
    free = [0] * n
    finished: list[int] = []
    waits, held = [], []
    for arrival, service in zip(arrivals, services):
        start = max(arrival, free.pop(0))
        insort(free, start + service)
        held.append(len(finished) - bisect_right(finished, arrival))
        insort(finished, start + service)
        waits.append(start - arrival)
    return waits, held


def _erlang_c(n: int, erlangs: Fraction) -> Fraction:
    top = erlangs**n / factorial(n) * n / (n - erlangs)
    below = sum(erlangs**k / Fraction(factorial(k)) for k in range(n))
    return top / (below + top)


def _block(
    waits: list[int], services: list[int], percentiles: tuple[str, ...]
) -> dict[str, object]:
    sojourns = [wait + service for wait, service in zip(waits, services)]
    return {
        "mean_wait_ns": _decimal(Fraction(sum(waits), len(waits)), 1),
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


def _row(
    config: DispatchConfig,
    n: int,
    load: str,
    samples: list[int],
    services: list[int],
) -> dict[str, object]:
    average = Fraction(sum(samples), len(samples))
    second = Fraction(sum(value * value for value in samples), len(samples))
    p = Fraction(load) * n * config.slot_ns / average
    _require(0 < p < 1, f"the load {load} on {n} replicas needs p in (0, 1)")
    erlangs = p / config.slot_ns * average
    arrivals = _arrivals(config.seed, config.requests, config.slot_ns, p)
    central_waits, central_held = _central(arrivals, services, n)
    policies = []
    for policy in ORDER:
        waits, held, chosen = _dispatch(arrivals, services, n, policy, config.seed)
        policies.append(
            {
                "policy": policy,
                **_block(waits, services, config.percentiles),
                "max_in_replica": max(held) + 1,
                "requests_per_replica": [chosen.count(index) for index in range(n)],
            }
        )
        if policy == "least-work":
            matches = waits == central_waits
    probability = _erlang_c(n, erlangs)
    rho = erlangs / n
    stale = []
    for refresh in config.refresh_ns if n > 1 else ():
        items = []
        for policy in STALE_ORDER:
            waits, held, herd = _stale(
                arrivals, services, n, policy, refresh, config.seed
            )
            items.append(
                {
                    "policy": policy,
                    **_block(waits, services, config.percentiles),
                    "max_in_replica": max(held) + 1,
                    "largest_herd": herd,
                }
            )
        stale.append({"refresh_ns": refresh, "policies": items})
    return {
        "replicas": n,
        "load": load,
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "offered_erlangs": _decimal(erlangs, 6),
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "model": {
            "erlang_c": _decimal(probability, 6),
            "split_mean_wait_ns": _decimal(
                p / config.slot_ns / n * second / (2 * (1 - rho)), 1
            ),
            "central_mean_wait_ns": _decimal(
                probability * second / (2 * average * (n - erlangs)), 1
            ),
        },
        "central": {
            **_block(central_waits, services, config.percentiles),
            "max_in_system": max(central_held) + 1,
        },
        "least_work_matches_central": matches,
        "policies": policies,
        "stale": stale,
    }


def verify_report(
    report: object, source_payload: bytes, *, config: DispatchConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except DispatchError as error:
        raise DispatchVerificationError(f"the report config is not valid: {error}")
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
        raise DispatchVerificationError(f"the source is not valid: {error}")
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
            "dispatch": DISPATCH_RULE,
            "policies": dict(POLICY_RULES),
            "board": BOARD_RULE,
            "stale_policies": dict(STALE_POLICY_RULES),
            "central": CENTRAL_RULE,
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
            _row(declared, n, load, samples, services)
            for n in declared.replicas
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
        "least_work_matches_central": sum(
            row["least_work_matches_central"] for row in expected["rows"]
        ),
        "stale_blocks": sum(len(row["stale"]) for row in expected["rows"]),
    }
