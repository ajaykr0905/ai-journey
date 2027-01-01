"""The sealed report of the speed drift lab.

For each scenario and each load, the report draws the open-loop arrivals of
the replica speeds lab on the fleet with the smaller capacity. The change
comes at the arrival of the change request. The report sends the same
requests with four reference policies. Then, for each alpha, it sends them
with each policy that learns the speeds from the responses. Each policy
block gives the mean wait, the mean sojourn time, the count of requests
that waited, the percentiles, the most requests at one replica and the
request count and total work of each replica. Then it gives the same
numbers for the phases before and after the change. A learned block also
gives the estimates at the change and after every response, in ns.

The report makes no new measurement: the replicas, their factors, the change
and the balancer are a model, and the service times are seeded draws from
recorded samples.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_draws import DRAW_RULE, arrival_times
from .arrivals_load import mean
from .dispatch_draws import SAMPLE_RULE
from .dispatch_services import service_samples, service_times
from .drift_config import DriftConfig
from .drift_phases import PHASE_RULE, PHASES, phase_block
from .drift_replicas import (
    DRIFT_RULE,
    LEARNED_RULES,
    REFERENCE_RULES,
    RESPONSE_RULE,
    DriftRun,
    run_drift,
)
from .drift_schedule import SCENARIO_RULE, Scenario, change_time
from .latency_tails_quantiles import NEAREST_RANK_RULE, nearest_rank
from .learned_estimate import ESTIMATE_RULE
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report
from .speeds_fleet import FLEET_RULE
from .speeds_model import probability_for_load
from .speeds_report import _block

KIND = "speed_drift"
REFERENCE = tuple(REFERENCE_RULES)
LEARNED = tuple(LEARNED_RULES)
PROBED = "probed-expected-delay"
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "replica_model": True,
    "speed_factors_model": True,
    "speed_change_model": True,
    "balancer_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "production_claim": False,
    "statement": (
        "The replicas, their slowdown factors, the change of the factors and the "
        "balancer are a model. Each factor changes once, at one time, and a "
        "request in service keeps its work time. Each replica reports its exact "
        "work time with each response, and the balancer sees each response at "
        "its finish, with no delay. The service times are seeded draws from the "
        "recorded end-to-end latencies of one side of the Day 87 serve-load run "
        "on one Apple host."
    ),
}


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _policy_block(run: DriftRun, percentiles: tuple[str, ...]) -> dict[str, object]:
    return {
        "policy": run.policy,
        **_block(run.waits, run.sojourns, percentiles),
        "max_in_replica": max(run.in_replica) + 1,
        "requests_per_replica": list(run.per_replica),
        "busy_ns": list(run.busy_ns),
        "phases": [phase_block(run, name, percentiles) for name in PHASES],
    }


def drift_row(
    config: DriftConfig,
    scenario: Scenario,
    load: str,
    samples: tuple[int, ...],
    services: tuple[int, ...],
) -> dict[str, object]:
    """The row of one scenario and one load."""

    p = probability_for_load(
        Fraction(load), scenario.load_fleet, config.slot_ns, samples
    )
    arrivals = arrival_times(config.seed, config.requests, config.slot_ns, p)
    change_ns = change_time(arrivals, config.change_request)
    reference = [
        _policy_block(
            run_drift(arrivals, services, scenario, change_ns, policy),
            config.percentiles,
        )
        for policy in REFERENCE
    ]
    learned = []
    for alpha in config.alphas:
        policies = []
        for policy in LEARNED:
            run = run_drift(
                arrivals,
                services,
                scenario,
                change_ns,
                policy,
                alpha=Fraction(alpha),
                probe_every=config.probe_every if policy == PROBED else None,
            )
            policies.append(
                {
                    **_policy_block(run, config.percentiles),
                    "estimates_at_change_ns": list(run.estimates_at_change),
                    "estimates_ns": list(run.estimates),
                }
            )
        learned.append({"alpha": alpha, "policies": policies})
    return {
        "scenario": scenario.name,
        "before": list(scenario.before),
        "after": list(scenario.after),
        "load": load,
        "slot_probability": _fraction(p),
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "change_ns": change_ns,
        "reference": reference,
        "learned": learned,
    }


def build_report(config: DriftConfig, payload: bytes) -> dict[str, object]:
    """Every row of the report, before the seal."""

    samples = service_samples(config, payload)
    services = service_times(config, payload)
    return {
        "schema_version": 1,
        "kind": KIND,
        "config": config.to_mapping(),
        "config_sha256": config.config_sha256,
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
        "rules": {
            "arrivals": DRAW_RULE,
            "service": SAMPLE_RULE,
            "fleet": FLEET_RULE,
            "scenario": SCENARIO_RULE,
            "drift": DRIFT_RULE,
            "reference": dict(REFERENCE_RULES),
            "response": RESPONSE_RULE,
            "estimate": ESTIMATE_RULE,
            "learned": dict(LEARNED_RULES),
            "phase": PHASE_RULE,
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
        "rows": [
            drift_row(config, scenario, load, samples, services)
            for scenario in config.scenarios
            for load in config.loads
        ],
    }


def sealed_report(config: DriftConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def _after(item: dict[str, object]) -> dict[str, object]:
    return item["phases"][PHASES.index("after")]


def summary_lines(report: dict[str, object]) -> list[str]:
    """For each row, one reference line and one learned line for each alpha.

    Each line gives the numbers of the phase after the change. The seal comes
    last.
    """

    lines = []
    for row in report["rows"]:
        head = f"scenario={row['scenario']} load={row['load']}"
        waits = " ".join(
            f"{item['policy']}={_after(item)['mean_wait_ns']}"
            for item in row["reference"]
        )
        lines.append(f"reference {head} after_mean_wait_ns {waits}")
        for block in row["learned"]:
            waits = " ".join(
                f"{item['policy']}={_after(item)['mean_wait_ns']}"
                for item in block["policies"]
            )
            tails = " ".join(
                f"{item['policy']}={_after(item)['percentiles'][-1]['sojourn_ns']}"
                for item in block["policies"]
            )
            tail = _after(block["policies"][0])["percentiles"][-1]["percentile"]
            lines.append(
                f"learned {head} alpha={block['alpha']} after_mean_wait_ns {waits} "
                f"after_p{tail}_sojourn_ns {tails}"
            )
    lines.append(
        f"drift={report[DIGEST_FIELD]} rows={len(report['rows'])} "
        f"requests={report['config']['requests']} "
        f"alphas={len(report['config']['alphas'])} "
        f"policies={len(LEARNED)} reference={len(REFERENCE)} "
        "new_measurement=false"
    )
    return lines
