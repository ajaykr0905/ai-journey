"""The sealed report of the learned speeds lab.

For each fleet and each load of the fleet, the report draws the open-loop
arrivals of the replica speeds lab. It sends the same requests to the
replicas with four reference policies of the speeds lab, which know the
factors or the counts. Then, for each alpha, it sends them with each policy
that learns the speeds from the responses. Each policy block gives the
mean wait, the mean sojourn time, the count of requests that waited, the
percentiles, the most requests at one replica and the request count and
total work of each replica. A learned block also gives the estimate of each
replica after every response, in ns.

The report makes no new measurement: the replicas, their factors and the
balancer are a model, and the service times are seeded draws from recorded
samples.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_draws import DRAW_RULE, arrival_times
from .arrivals_load import mean
from .dispatch_draws import CHOICE_RULE, SAMPLE_RULE
from .dispatch_services import service_samples, service_times
from .latency_tails_quantiles import NEAREST_RANK_RULE, nearest_rank
from .learned_config import LearnedConfig
from .learned_estimate import ESTIMATE_RULE
from .learned_replicas import (
    LEARNED_POLICIES,
    LEARNED_RULES,
    RESPONSE_RULE,
    run_learned,
)
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report
from .speeds_fleet import FLEET_RULE
from .speeds_model import probability_for_load
from .speeds_replicas import POLICY_RULES, SPEEDS_RULE, SpeedsRun, run_speeds
from .speeds_report import _block, fleet_text

KIND = "learned_speeds"
REFERENCE = (
    "round-robin",
    "weighted-round-robin",
    "shortest-queue",
    "shortest-expected-delay",
)
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "replica_model": True,
    "speed_factors_model": True,
    "balancer_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "production_claim": False,
    "statement": (
        "The replicas, their slowdown factors and the balancer are a model. "
        "Each replica serves one request at a time and reports its exact work "
        "time with each response. The balancer sees each response at its "
        "finish, with no delay. The service times are seeded draws from the "
        "recorded end-to-end latencies of one side of the Day 87 serve-load run "
        "on one Apple host."
    ),
}


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _policy_block(run: SpeedsRun, percentiles: tuple[str, ...]) -> dict[str, object]:
    return {
        "policy": run.policy,
        **_block(run.waits, run.sojourns, percentiles),
        "max_in_replica": max(run.in_replica) + 1,
        "requests_per_replica": list(run.per_replica),
        "busy_ns": list(run.busy_ns),
    }


def learned_row(
    config: LearnedConfig,
    fleet: tuple[int, ...],
    load: str,
    samples: tuple[int, ...],
    services: tuple[int, ...],
) -> dict[str, object]:
    """The row of one fleet and one load of the fleet."""

    p = probability_for_load(Fraction(load), fleet, config.slot_ns, samples)
    arrivals = arrival_times(config.seed, config.requests, config.slot_ns, p)
    reference = [
        _policy_block(
            run_speeds(arrivals, services, fleet, policy, seed=config.seed),
            config.percentiles,
        )
        for policy in REFERENCE
    ]
    learned = []
    for alpha in config.alphas:
        policies = []
        for policy in LEARNED_POLICIES:
            found = run_learned(arrivals, services, fleet, policy, Fraction(alpha))
            policies.append(
                {
                    **_policy_block(found.run, config.percentiles),
                    "estimates_ns": list(found.estimates),
                }
            )
        learned.append({"alpha": alpha, "policies": policies})
    return {
        "fleet": list(fleet),
        "load": load,
        "slot_probability": _fraction(p),
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "reference": reference,
        "learned": learned,
    }


def build_report(config: LearnedConfig, payload: bytes) -> dict[str, object]:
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
            "choice": CHOICE_RULE,
            "service": SAMPLE_RULE,
            "fleet": FLEET_RULE,
            "speeds": SPEEDS_RULE,
            "reference": {policy: POLICY_RULES[policy] for policy in REFERENCE},
            "response": RESPONSE_RULE,
            "estimate": ESTIMATE_RULE,
            "learned": dict(LEARNED_RULES),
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
            learned_row(config, fleet, load, samples, services)
            for fleet in config.fleets
            for load in config.loads
        ],
    }


def sealed_report(config: LearnedConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def summary_lines(report: dict[str, object]) -> list[str]:
    """For each row, one reference line and one learned line for each alpha.

    The seal comes last.
    """

    lines = []
    for row in report["rows"]:
        head = f"fleet={fleet_text(row['fleet'])} load={row['load']}"
        waits = " ".join(
            f"{item['policy']}={item['mean_wait_ns']}" for item in row["reference"]
        )
        lines.append(f"reference {head} mean_wait_ns {waits}")
        for block in row["learned"]:
            waits = " ".join(
                f"{item['policy']}={item['mean_wait_ns']}" for item in block["policies"]
            )
            tails = " ".join(
                f"{item['policy']}={item['percentiles'][-1]['sojourn_ns']}"
                for item in block["policies"]
            )
            tail = block["policies"][0]["percentiles"][-1]["percentile"]
            lines.append(
                f"learned {head} alpha={block['alpha']} mean_wait_ns {waits} "
                f"p{tail}_sojourn_ns {tails}"
            )
    lines.append(
        f"learned={report[DIGEST_FIELD]} rows={len(report['rows'])} "
        f"requests={report['config']['requests']} "
        f"alphas={len(report['config']['alphas'])} "
        f"policies={len(LEARNED_POLICIES)} reference={len(REFERENCE)} "
        "new_measurement=false"
    )
    return lines
