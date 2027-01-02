"""The sealed report of the hedged requests lab.

For each fleet and each load of the fleet, the report draws the open-loop
arrivals of the replica speeds lab and sends them with no hedge. The
percentiles of those sojourn times give the hedge delays. Then the report
sends the same requests, with the same copy times, for each delay and each
mode of the other copy. Each block gives the mean wait, the mean sojourn
time, the count of requests that waited, the percentiles, the busy time of
each replica and its sum. A hedged block also gives the hedge rate, the
copies that won, the wasted work and the extra work over the run with no
hedge.

The report makes no new measurement: the replicas, their factors, the
hedge and the balancer are a model, and the service times are seeded draws
from recorded samples.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_draws import DRAW_RULE, arrival_times
from .arrivals_load import mean
from .dispatch_draws import SAMPLE_RULE
from .dispatch_services import service_samples, service_times
from .hedge_config import HedgeConfig
from .hedge_delays import COPY_RULE, DELAY_RULE, NO_HEDGE, copy_times, hedge_delay
from .hedge_replicas import HEDGE_RULE, MODE_RULES, HedgeRun, run_hedged
from .hedge_work import WORK_RULE, work_block
from .latency_tails_quantiles import NEAREST_RANK_RULE, nearest_rank
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report
from .speeds_fleet import FLEET_RULE, capacity
from .speeds_model import probability_for_load
from .speeds_report import _block

KIND = "hedged_requests"
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "replica_model": True,
    "speed_factors_model": True,
    "hedge_model": True,
    "balancer_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "production_claim": False,
    "statement": (
        "The replicas, their slowdown factors, the hedge and the balancer are a "
        "model. Each replica serves one copy at a time in FIFO order, and a slow "
        "replica takes a fixed multiple of the service time. The balancer knows "
        "the work left at each replica, and a cancel stops the other copy at "
        "once, with no cost and no delay. The two copies of a request take "
        "independent draws of the service time. The service times are seeded "
        "draws from the recorded end-to-end latencies of one side of the Day 87 "
        "serve-load run on one Apple host."
    ),
}


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _run_block(run: HedgeRun, percentiles: tuple[str, ...]) -> dict[str, object]:
    return {
        **_block(run.waits, run.sojourns, percentiles),
        "busy_ns": list(run.busy_ns),
        "busy_total_ns": sum(run.busy_ns),
    }


def hedge_row(
    config: HedgeConfig,
    fleet: tuple[int, ...],
    load: str,
    samples: tuple[int, ...],
    services: tuple[int, ...],
    copies: tuple[int, ...],
) -> dict[str, object]:
    """The row of one fleet and one load."""

    p = probability_for_load(Fraction(load), fleet, config.slot_ns, samples)
    arrivals = arrival_times(config.seed, config.requests, config.slot_ns, p)

    def run(delay_ns: int | None, mode: str) -> HedgeRun:
        return run_hedged(
            arrivals,
            services,
            copies,
            fleet,
            seed=config.seed,
            delay_ns=delay_ns,
            mode=mode,
        )

    baseline = run(None, "cancel")
    busy = sum(baseline.busy_ns)
    delays = [
        {"delay": item, "delay_ns": hedge_delay(baseline.sojourns, item)}
        for item in config.delays
    ]
    hedged = []
    for delay in delays:
        for mode in config.modes:
            found = run(delay["delay_ns"], mode)
            hedged.append(
                {
                    "delay": delay["delay"],
                    "delay_ns": delay["delay_ns"],
                    "mode": mode,
                    **_block(found.waits, found.sojourns, config.percentiles),
                    **work_block(found, busy),
                }
            )
    return {
        "fleet": list(fleet),
        "load": load,
        "capacity": _fraction(capacity(fleet)),
        "slot_probability": _fraction(p),
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "baseline": {"delay": NO_HEDGE, **_run_block(baseline, config.percentiles)},
        "delays": delays,
        "hedged": hedged,
    }


def build_report(config: HedgeConfig, payload: bytes) -> dict[str, object]:
    """Every row of the report, before the seal."""

    samples = service_samples(config, payload)
    services = service_times(config, payload)
    copies = copy_times(config.seed, config.requests, samples)
    return {
        "schema_version": 1,
        "kind": KIND,
        "config": config.to_mapping(),
        "config_sha256": config.config_sha256,
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
        "rules": {
            "arrivals": DRAW_RULE,
            "service": SAMPLE_RULE,
            "copy": COPY_RULE,
            "fleet": FLEET_RULE,
            "delay": DELAY_RULE,
            "hedge": HEDGE_RULE,
            "modes": {mode: MODE_RULES[mode] for mode in config.modes},
            "work": WORK_RULE,
            "percentile": NEAREST_RANK_RULE,
        },
        "service": {
            "samples": len(samples),
            "sample_mean_ns": decimal_text(mean(samples), 1),
            "drawn_mean_ns": decimal_text(mean(services), 1),
            "copy_mean_ns": decimal_text(mean(copies), 1),
            "percentiles": [
                {"percentile": item, "service_ns": nearest_rank(services, item)}
                for item in config.percentiles
            ],
        },
        "rows": [
            hedge_row(config, fleet, load, samples, services, copies)
            for fleet in config.fleets
            for load in config.loads
        ],
    }


def sealed_report(config: HedgeConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def _tail(block: dict[str, object]) -> int:
    return block["percentiles"][-1]["sojourn_ns"]


def summary_lines(report: dict[str, object]) -> list[str]:
    """For each row, the tail sojourn time and the extra work of each run.

    Each hedged run has the name ``d<delay>-<mode>``. The seal comes last.
    """

    lines = []
    for row in report["rows"]:
        baseline = row["baseline"]
        tail = baseline["percentiles"][-1]["percentile"]
        names = [f"d{item['delay']}-{item['mode']}" for item in row["hedged"]]
        tails = " ".join(
            f"{name}={_tail(item)}" for name, item in zip(names, row["hedged"])
        )
        extra = " ".join(
            f"{name}={item['extra_work']}" for name, item in zip(names, row["hedged"])
        )
        fleet = "-".join(str(factor) for factor in row["fleet"])
        lines.append(
            f"fleet={fleet} load={row['load']} p{tail}_sojourn_ns "
            f"none={_tail(baseline)} {tails} extra_work {extra}"
        )
    config = report["config"]
    lines.append(
        f"hedge={report[DIGEST_FIELD]} rows={len(report['rows'])} "
        f"requests={config['requests']} delays={len(config['delays'])} "
        f"modes={len(config['modes'])} new_measurement=false"
    )
    return lines
