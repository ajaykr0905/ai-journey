"""The sealed report of the open-loop arrivals lab.

For each offered load, the report draws the open-loop arrivals, serves
them in the one-server queue with the recorded service times, and gives:

- the slot probability, as an exact fraction,
- the nearest-rank percentiles of the service time, the queue wait and the
  sojourn time, with a mark on each percentile that is only the maximum,
- the simulated mean wait beside the M/G/1 mean wait, when ``rho < 1``,
- the count of requests that waited, the most requests in the system and
  the busy fraction of the server over the run,
- a closed-loop sender on the same schedule: its late sends, the latency
  that it records from each send and the latency from the intended send,
- a sweep of the closed-loop sender over 1 to 32 connections.

Beside the loads, the report gives a fixed-concurrency test with the same
connection counts and no send schedule.

A closed-loop test at concurrency 1 sees the service time only. The
sojourn time is what an open-loop client sees. The report makes no new
measurement: the queue is a model, and the service times are recorded.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_closed import (
    CLOSED_RULE,
    CONNECTIONS,
    CONNECTIONS_RULE,
    FIXED_RULE,
    closed_loop_block,
    connection_rows,
    run_closed_loop,
    run_fixed_concurrency,
)
from .arrivals_config import ArrivalsConfig
from .arrivals_draws import DRAW_RULE, arrival_times
from .arrivals_load import LOAD_RULE, mean, pk_mean_wait, probability_for_load
from .arrivals_queue import QUEUE_RULE, QueueRun, cycle, run_queue
from .arrivals_services import service_samples
from .latency_tails_quantiles import NEAREST_RANK_RULE, is_maximum, nearest_rank
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report

KIND = "open_loop_arrivals"
SERVICE_RULE = (
    "request i gets service sample i mod n of the declared side and metric, "
    "in pass order"
)
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "queue_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "production_claim": False,
    "statement": (
        "The queue is a model with one server. Its service times are the "
        "recorded end-to-end latencies of one side of the Day 87 serve-load run "
        "on one Apple host. A real server at concurrency 1 adds its own "
        "overhead, and a batching server does not serve one request at a time."
    ),
}


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def load_row(
    config: ArrivalsConfig, load: str, services: tuple[int, ...]
) -> tuple[dict[str, object], QueueRun]:
    """The row of one offered load, and its queue run."""

    rho = Fraction(load)
    p = probability_for_load(rho, config.slot_ns, services)
    arrivals = arrival_times(config.seed, config.requests, config.slot_ns, p)
    run = run_queue(arrivals, services)
    pk = pk_mean_wait(p, config.slot_ns, services)
    count = len(services)
    percentiles = [
        {
            "percentile": item,
            "is_maximum": is_maximum(count, item),
            "service_ns": nearest_rank(run.services, item),
            "wait_ns": nearest_rank(run.waits, item),
            "sojourn_ns": nearest_rank(run.sojourns, item),
        }
        for item in config.percentiles
    ]
    row = {
        "load": load,
        "slot_probability": _fraction(p),
        "arrival_span_ns": run.arrivals[-1] - run.arrivals[0],
        "mean_service_ns": decimal_text(mean(services), 1),
        "mean_wait_ns": decimal_text(Fraction(sum(run.waits), count), 1),
        "pk_mean_wait_ns": None if pk is None else decimal_text(pk, 1),
        "steady_state": pk is not None,
        "waited": sum(1 for wait in run.waits if wait > 0),
        "max_in_system": max(run.in_system) + 1,
        "busy_fraction": decimal_text(Fraction(run.busy_ns, run.span_ns), 6),
        "percentiles": percentiles,
        "closed_loop": closed_loop_block(
            run_closed_loop(arrivals, services), config.percentiles
        ),
        "connections": connection_rows(arrivals, services, config.percentiles[-1]),
    }
    return row, run


def fixed_concurrency_rows(
    services: tuple[int, ...], percentile: str
) -> list[dict[str, object]]:
    """The throughput and the latency of a fixed-concurrency test."""

    rows = []
    for count in CONNECTIONS:
        run = run_fixed_concurrency(services, connections=count)
        rows.append(
            {
                "connections": count,
                "requests_per_s": decimal_text(
                    Fraction(len(services) * 10**9, run.finishes[-1]), 3
                ),
                "mean_latency_ns": decimal_text(
                    Fraction(sum(run.recorded), len(services)), 1
                ),
                "percentile": percentile,
                "latency_ns": nearest_rank(run.recorded, percentile),
            }
        )
    return rows


def build_report(config: ArrivalsConfig, payload: bytes) -> dict[str, object]:
    """Every row of the report, before the seal."""

    services = cycle(service_samples(config, payload), config.requests)
    return {
        "schema_version": 1,
        "kind": KIND,
        "config": config.to_mapping(),
        "config_sha256": config.config_sha256,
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
        "loads": [load_row(config, load, services)[0] for load in config.loads],
        "fixed_concurrency": fixed_concurrency_rows(services, config.percentiles[-1]),
    }


def sealed_report(config: ArrivalsConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def summary_lines(report: dict[str, object]) -> list[str]:
    """For each load, one open-loop, one closed-loop and one sweep line.

    Then one fixed-concurrency line. The seal line comes last.
    """

    lines = []
    for row in report["loads"]:
        tail = row["percentiles"][-1]
        lines.append(
            f"arrivals load={row['load']} waited={row['waited']} "
            f"max_in_system={row['max_in_system']} mean_wait_ns={row['mean_wait_ns']} "
            f"pk_mean_wait_ns={row['pk_mean_wait_ns']} p{tail['percentile']} "
            f"service_ns={tail['service_ns']} sojourn_ns={tail['sojourn_ns']}"
        )
    for row in report["loads"]:
        closed = row["closed_loop"]
        tail = closed["percentiles"][-1]
        lines.append(
            f"closed_loop load={row['load']} delayed_sends={closed['delayed_sends']} "
            f"sent_by_schedule_end={closed['sent_by_schedule_end']} "
            f"max_send_lag_ns={closed['max_send_lag_ns']} p{tail['percentile']} "
            f"recorded_ns={tail['recorded_ns']} corrected_ns={tail['corrected_ns']} "
            f"hidden_ns={tail['hidden_ns']}"
        )
    for row in report["loads"]:
        sweep = row["connections"]
        hidden = ",".join(
            f"{item['connections']}:{item['hidden_ns']}" for item in sweep
        )
        lines.append(
            f"connections load={row['load']} p{sweep[0]['percentile']} "
            f"hidden_ns={hidden}"
        )
    fixed = report["fixed_concurrency"]
    rates = {row["requests_per_s"] for row in fixed}
    latency = ",".join(f"{row['connections']}:{row['latency_ns']}" for row in fixed)
    lines.append(
        f"fixed_concurrency requests_per_s={'/'.join(sorted(rates))} "
        f"p{fixed[0]['percentile']} latency_ns={latency}"
    )
    steady = sum(row["steady_state"] for row in report["loads"])
    lines.append(
        f"arrivals={report[DIGEST_FIELD]} loads={len(report['loads'])} "
        f"requests={report['config']['requests']} steady_loads={steady} "
        "new_measurement=false"
    )
    return lines
