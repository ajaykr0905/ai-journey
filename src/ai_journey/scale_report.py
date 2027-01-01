"""The sealed report of the autoscaling lab.

The report draws the open-loop arrivals of the load steps once, and each
request gets one seeded draw of the recorded service samples. It sends the
same requests to each static fleet, and then to each autoscaler with each
warm-up delay. Each row gives the mean wait, the mean sojourn time, the
count of requests that waited and the percentiles of the whole run, the
cost in replica-time, the scale events and the most provisioned replicas.
Then it gives the same numbers for each step of the load and for the
window after the step up.

The report makes no new measurement: the replicas, the load steps, the
warm-up and the autoscaler are a model, and the service times are seeded
draws from recorded samples.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_draws import DRAW_RULE
from .arrivals_load import mean
from .dispatch_draws import SAMPLE_RULE, sample_index
from .dispatch_services import service_samples
from .latency_tails_quantiles import NEAREST_RANK_RULE, nearest_rank
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report
from .scale_config import ScaleConfig
from .scale_phases import PHASE_RULE, WINDOW_RULE, step_blocks, window_block
from .scale_policy import LIMITS_RULE, SIGNAL_RULE, Autoscaler
from .scale_replicas import FLEET_RULE, SCALE_RULE, FleetRun, run_fleet
from .scale_schedule import STEP_RULE, slot_probability, step_up_ns, stepped_arrivals
from .speeds_report import _block

KIND = "autoscaling"
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "replica_model": True,
    "load_steps_model": True,
    "warmup_model": True,
    "autoscaler_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "kubernetes": False,
    "production_claim": False,
    "statement": (
        "The replicas, the steps of the offered load, the warm-up delay and the "
        "autoscaler are a model. Each replica serves one request at a time from "
        "one central FIFO queue, a new replica serves nothing until its warm-up "
        "ends and then serves at full speed, and the autoscaler sees its signal "
        "at each check with no delay. The service times are seeded draws from "
        "the recorded end-to-end latencies of one side of the Day 87 serve-load "
        "run on one Apple host."
    ),
}


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _row(
    config: ScaleConfig,
    arrivals: tuple[int, ...],
    run: FleetRun,
    head: dict[str, object],
) -> dict[str, object]:
    return {
        **head,
        **_block(run.waits, run.sojourns, config.percentiles),
        "replica_ns": run.replica_ns,
        "replica_seconds": decimal_text(Fraction(run.replica_ns, 10**9), 3),
        "end_ns": run.end_ns,
        "scale_ups": sum(1 for event in run.events if event.move == 1),
        "scale_downs": sum(1 for event in run.events if event.move == -1),
        "max_provisioned": run.max_provisioned,
        "events": [[e.time_ns, e.move, e.provisioned] for e in run.events],
        "steps": step_blocks(run, arrivals, config.steps, config.percentiles),
        "window": window_block(
            run, arrivals, config.steps, config.window_ns, config.percentiles
        ),
    }


def _autoscaler_head(autoscaler: Autoscaler, warmup_ns: int, initial: int) -> dict:
    return {
        "fleet": autoscaler.name,
        "kind": "autoscaler",
        "signal": autoscaler.signal,
        "up": _fraction(autoscaler.up),
        "down": _fraction(autoscaler.down),
        "warmup_ns": warmup_ns,
        "initial_replicas": initial,
    }


def build_report(config: ScaleConfig, payload: bytes) -> dict[str, object]:
    """Every row of the report, before the seal."""

    samples = service_samples(config, payload)
    arrivals = stepped_arrivals(config.seed, config.steps, config.slot_ns, samples)
    services = tuple(
        samples[sample_index(config.seed, index, len(samples))]
        for index in range(len(arrivals))
    )
    end_ns = sum(step.duration_ns for step in config.steps)
    average = Fraction(sum(samples), len(samples))
    rows = []
    for name, replicas in config.static_fleets:
        run = run_fleet(arrivals, services, end_ns, replicas)
        head = {
            "fleet": name,
            "kind": "static",
            "signal": None,
            "up": None,
            "down": None,
            "warmup_ns": None,
            "initial_replicas": replicas,
        }
        rows.append(_row(config, arrivals, run, head))
    for autoscaler in config.autoscalers:
        for warmup_ns in config.warmups_ns:
            run = run_fleet(
                arrivals,
                services,
                end_ns,
                config.initial_replicas,
                warmup_ns=warmup_ns,
                autoscaler=autoscaler,
                limits=config.limits,
            )
            head = _autoscaler_head(autoscaler, warmup_ns, config.initial_replicas)
            rows.append(_row(config, arrivals, run, head))
    offered = [step.offered for step in config.steps]
    weighted = sum(s.offered * s.duration_ns for s in config.steps) / end_ns
    return {
        "schema_version": 1,
        "kind": KIND,
        "config": config.to_mapping(),
        "config_sha256": config.config_sha256,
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
            "sample_mean_ns": decimal_text(mean(samples), 1),
            "drawn_mean_ns": decimal_text(mean(services), 1),
            "percentiles": [
                {"percentile": item, "service_ns": nearest_rank(services, item)}
                for item in config.percentiles
            ],
        },
        "load": {
            "requests": len(arrivals),
            "schedule_end_ns": end_ns,
            "step_up_ns": step_up_ns(config.steps),
            "slot_probabilities": [
                _fraction(slot_probability(item, config.slot_ns, average))
                for item in offered
            ],
            "mean_offered": _fraction(weighted),
            "peak_offered": _fraction(max(offered)),
        },
        "rows": rows,
    }


def sealed_report(config: ScaleConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def summary_lines(report: dict[str, object]) -> list[str]:
    """One line for each row, then the seal.

    Each line gives the mean and the last percentile of the sojourn time of
    the whole run, the same percentile in the window after the step up, the
    cost in replica-seconds and the count of scale events.
    """

    lines = []
    for row in report["rows"]:
        tail = row["percentiles"][-1]
        warmup = "none" if row["warmup_ns"] is None else row["warmup_ns"]
        lines.append(
            f"{row['kind']} fleet={row['fleet']} warmup_ns={warmup} "
            f"mean_sojourn_ns={row['mean_sojourn_ns']} "
            f"p{tail['percentile']}_sojourn_ns={tail['sojourn_ns']} "
            f"window_p{tail['percentile']}_sojourn_ns="
            f"{row['window']['percentiles'][-1]['sojourn_ns']} "
            f"replica_seconds={row['replica_seconds']} "
            f"scale_events={len(row['events'])}"
        )
    config = report["config"]
    lines.append(
        f"scale={report[DIGEST_FIELD]} rows={len(report['rows'])} "
        f"requests={report['load']['requests']} "
        f"static={len(config['static_fleets'])} "
        f"autoscalers={len(config['autoscalers'])} "
        f"warmups={len(config['warmups_ns'])} new_measurement=false"
    )
    return lines
