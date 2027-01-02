"""Check an autoscaling report with code of its own.

The verifier does not call the builder. It reads the service samples with
the request rebuild of the latency tails verifier, which runs the Day 87
verifier first. It draws the stepped arrivals slot by slot and the service
draws with the helpers of the dispatch verifier. It runs each fleet with a
loop of its own: the replica state is a set of parallel lists, and a heap
holds the future finish and warm-up times. It cuts each run into the steps
and the window with the arrival times, and it compares the canonical JSON
bytes of the whole report and the seal.
"""

from __future__ import annotations

import heapq
import json
from collections import deque
from fractions import Fraction
from hashlib import sha256

from .arrivals_draws import DRAW_RULE
from .dispatch_draws import SAMPLE_RULE, DispatchError
from .dispatch_verify import _canonical, _decimal, _draw, _rank
from .latency_tails_quantiles import NEAREST_RANK_RULE
from .latency_tails_verify import LatencyTailsVerificationError, _samples
from .scale_config import ScaleConfig, parse_config
from .scale_phases import PHASE_RULE, WINDOW_RULE
from .scale_policy import LIMITS_RULE, SIGNAL_RULE
from .scale_replicas import FLEET_RULE, SCALE_RULE
from .scale_report import EVIDENCE_BOUNDARY, KIND
from .scale_schedule import STEP_RULE
from .speeds_verify import _block

DIGEST_FIELD = "report_sha256"


class ScaleVerificationError(ValueError):
    """Raised when a report does not match its config and source."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ScaleVerificationError(message)


def _text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _arrivals(config: ScaleConfig, average: Fraction) -> list[int]:
    times, slot = [], 0
    for step in config.steps:
        p = step.offered * config.slot_ns / average
        _require(0 < p < 1, f"the offered load {step.offered} needs p in (0, 1)")
        for _ in range(step.duration_ns // config.slot_ns):
            digest = sha256(f"{config.seed}:arrival:{slot}".encode("ascii")).digest()
            if int.from_bytes(digest[:8], "big") * p.denominator < p.numerator * 2**64:
                times.append(slot * config.slot_ns)
            slot += 1
    return times


class _Run:
    def __init__(self) -> None:
        self.waits: list[int] = []
        self.sojourns: list[int] = []
        self.spans: list[tuple[int, int]] = []
        self.events: list[list[int]] = []
        self.end = 0


def _simulate(
    arrivals: list[int],
    services: list[int],
    end_ns: int,
    initial: int,
    warmup: int,
    scaler: object | None,
    limits: object | None,
) -> _Run:
    begin = [0] * initial
    ready = [0] * initial
    stop: list[int | None] = [None] * initial
    free = [0] * initial
    drain = [False] * initial
    starts = [0] * len(arrivals)
    queue: deque[int] = deque()
    future: list[int] = []
    nxt, now, last_finish = 0, -1, 0
    check = limits.interval_ns if scaler is not None else None
    run = _Run()

    def open_replicas() -> list[int]:
        return [r for r in range(len(begin)) if stop[r] is None and not drain[r]]

    def serving() -> int:
        return sum(1 for r in range(len(begin)) if stop[r] is None and free[r] > now)

    def dispatch() -> None:
        nonlocal last_finish
        for r in open_replicas():
            if not queue:
                return
            if ready[r] <= now and free[r] <= now:
                request = queue.popleft()
                starts[request] = now
                free[r] = now + services[request]
                last_finish = max(last_finish, free[r])
                heapq.heappush(future, free[r])

    while True:
        if check is not None and not (nxt < len(arrivals) or queue or serving()):
            check = None
        while future and future[0] <= now:
            heapq.heappop(future)
        options = [future[0]] if future else []
        if nxt < len(arrivals):
            options.append(arrivals[nxt])
        if check is not None:
            options.append(check)
        if not options:
            break
        now = min(options)
        for r in range(len(begin)):
            if drain[r] and stop[r] is None and free[r] <= now:
                stop[r] = free[r]
        while nxt < len(arrivals) and arrivals[nxt] == now:
            queue.append(nxt)
            nxt += 1
        dispatch()
        if check == now:
            count = len(open_replicas())
            busy = serving()
            value = Fraction(
                len(queue) + busy if scaler.signal == "queue" else busy, count
            )
            move = 1 if value > scaler.up else -1 if value < scaler.down else 0
            held = run.events and now - run.events[-1][0] < limits.cooldown_ns
            inside = limits.min_replicas <= count + move <= limits.max_replicas
            if move and inside and not held:
                if move == 1:
                    begin.append(now)
                    ready.append(now + warmup)
                    stop.append(None)
                    free.append(0)
                    drain.append(False)
                    heapq.heappush(future, now + warmup)
                else:
                    r = open_replicas()[-1]
                    if free[r] > now:
                        drain[r] = True
                    else:
                        stop[r] = now
                run.events.append([now, move, count + move])
                dispatch()
            check += limits.interval_ns
    run.end = max(end_ns, last_finish)
    run.waits = [s - a for s, a in zip(starts, arrivals)]
    run.sojourns = [w + s for w, s in zip(run.waits, services)]
    run.spans = [
        (b, run.end if s is None else min(s, run.end)) for b, s in zip(begin, stop)
    ]
    return run


def _part(run: _Run, arrivals: list[int], low: int, high: int, percentiles) -> dict:
    picked = [i for i, a in enumerate(arrivals) if low <= a < high]
    _require(picked, f"no request arrives in [{low}, {high})")
    return {
        "requests": len(picked),
        **_block(
            [run.waits[i] for i in picked],
            [run.sojourns[i] for i in picked],
            percentiles,
        ),
        "replica_ns": sum(
            max(0, min(stop, high) - max(start, low)) for start, stop in run.spans
        ),
    }


def _row(config: ScaleConfig, arrivals, run: _Run, head: dict) -> dict:
    steps, start = [], 0
    for index, step in enumerate(config.steps):
        block = _part(
            run, arrivals, start, start + step.duration_ns, config.percentiles
        )
        cost = block.pop("replica_ns")
        steps.append(
            {
                "step": index,
                "offered": _text(step.offered),
                "start_ns": start,
                **block,
                "replica_ns": cost,
            }
        )
        start += step.duration_ns
    up = _step_up(config)
    total = sum(stop - start for start, stop in run.spans)
    return {
        **head,
        **_block(run.waits, run.sojourns, config.percentiles),
        "replica_ns": total,
        "replica_seconds": _decimal(Fraction(total, 10**9), 3),
        "end_ns": run.end,
        "scale_ups": sum(1 for event in run.events if event[1] == 1),
        "scale_downs": sum(1 for event in run.events if event[1] == -1),
        "max_provisioned": max(
            [head["initial_replicas"], *(event[2] for event in run.events)]
        ),
        "events": run.events,
        "steps": steps,
        "window": {
            "start_ns": up,
            "window_ns": config.window_ns,
            **_part(run, arrivals, up, up + config.window_ns, config.percentiles),
        },
    }


def _step_up(config: ScaleConfig) -> int:
    start = 0
    for before, after in zip(config.steps, config.steps[1:]):
        start += before.duration_ns
        if after.offered > before.offered:
            return start
    raise ScaleVerificationError("the schedule has no step up")


def _rows(config: ScaleConfig, arrivals, services) -> list[dict]:
    end = sum(step.duration_ns for step in config.steps)
    rows = []
    for name, size in config.static_fleets:
        run = _simulate(arrivals, services, end, size, 0, None, None)
        head = {
            "fleet": name,
            "kind": "static",
            "signal": None,
            "up": None,
            "down": None,
            "warmup_ns": None,
            "initial_replicas": size,
        }
        rows.append(_row(config, arrivals, run, head))
    for scaler in config.autoscalers:
        for warmup in config.warmups_ns:
            run = _simulate(
                arrivals,
                services,
                end,
                config.initial_replicas,
                warmup,
                scaler,
                config.limits,
            )
            head = {
                "fleet": scaler.name,
                "kind": "autoscaler",
                "signal": scaler.signal,
                "up": _text(scaler.up),
                "down": _text(scaler.down),
                "warmup_ns": warmup,
                "initial_replicas": config.initial_replicas,
            }
            rows.append(_row(config, arrivals, run, head))
    return rows


def verify_report(
    report: object, source_payload: bytes, *, config: ScaleConfig | None = None
) -> dict[str, object]:
    """Rebuild the whole report and compare its bytes and its seal."""

    _require(type(report) is dict, "the report must be a JSON object")
    _require(report.get("kind") == KIND, f"the report kind must be {KIND}")
    try:
        declared = parse_config(report.get("config"))
    except DispatchError as error:
        raise ScaleVerificationError(f"the report config is not valid: {error}")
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
        pooled = _samples(json.loads(source_payload))
    except (ValueError, LatencyTailsVerificationError) as error:
        raise ScaleVerificationError(f"the source is not valid: {error}")
    _require(declared.side in pooled, f"the source has no side {declared.side!r}")
    samples = pooled[declared.side][declared.metric]
    average = Fraction(sum(samples), len(samples))
    arrivals = _arrivals(declared, average)
    _require(arrivals, "the schedule gives no arrival")
    services = [
        samples[_draw(f"{declared.seed}:service:{index}", len(samples))]
        for index in range(len(arrivals))
    ]
    end = sum(step.duration_ns for step in declared.steps)
    offered = [step.offered for step in declared.steps]
    expected = {
        "schema_version": 1,
        "kind": KIND,
        "config": declared.to_mapping(),
        "config_sha256": declared.config_sha256,
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
        "rules": {
            "arrivals": DRAW_RULE,
            "steps": STEP_RULE,
            "service": SAMPLE_RULE,
            "fleet": FLEET_RULE,
            "scale": SCALE_RULE,
            "signal": SIGNAL_RULE,
            "limits": LIMITS_RULE,
            "phase": PHASE_RULE,
            "window": WINDOW_RULE,
            "percentile": NEAREST_RANK_RULE,
        },
        "service": {
            "samples": len(samples),
            "sample_mean_ns": _decimal(average, 1),
            "drawn_mean_ns": _decimal(Fraction(sum(services), len(services)), 1),
            "percentiles": [
                {"percentile": item, "service_ns": _rank(services, item)}
                for item in declared.percentiles
            ],
        },
        "load": {
            "requests": len(arrivals),
            "schedule_end_ns": end,
            "step_up_ns": _step_up(declared),
            "slot_probabilities": [
                _text(item * declared.slot_ns / average) for item in offered
            ],
            "mean_offered": _text(
                sum(s.offered * s.duration_ns for s in declared.steps) / end
            ),
            "peak_offered": _text(max(offered)),
        },
        "rows": _rows(declared, arrivals, services),
    }
    seal = sha256(_canonical(expected)).hexdigest()
    _require(report.get(DIGEST_FIELD) == seal, "the report seal does not match")
    expected[DIGEST_FIELD] = seal
    _require(
        _canonical(report) == _canonical(expected),
        "the report does not match its rebuild",
    )
    rows = expected["rows"]
    _require(
        all(sum(s["requests"] for s in row["steps"]) == len(arrivals) for row in rows),
        "the steps of a row do not hold each request",
    )
    _require(
        all(
            row["scale_ups"] + row["scale_downs"] == len(row["events"]) for row in rows
        ),
        "the scale events of a row do not add up",
    )
    return {
        "report_sha256": seal,
        "rows": len(rows),
        "requests": len(arrivals),
        "static": len(declared.static_fleets),
        "autoscalers": len(declared.autoscalers),
        "warmups": len(declared.warmups_ns),
    }
