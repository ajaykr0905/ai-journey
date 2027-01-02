"""The sealed report of the load shedding lab.

For each offered load, the report draws the open-loop arrivals of the
fleet and sends the same requests with each admission policy: admit all,
the bounded queue with each bound, the global limit with each limit and
the wait limit with the SLO. Each policy block gives the counts of
admitted and rejected requests, the reject rate, the mean wait and the
mean sojourn time of the admitted requests, their sojourn percentiles and
maximum, the count within the SLO and the goodput. Then it gives the same
sojourn numbers for the early and the late half of the requests.

The report makes no new measurement: the replicas, the balancer and the
admission policies are a model, and the service times are seeded draws
from recorded samples.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_draws import DRAW_RULE
from .arrivals_load import mean
from .dispatch_draws import SAMPLE_RULE
from .dispatch_services import service_samples, service_times
from .latency_tails_quantiles import NEAREST_RANK_RULE, nearest_rank
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report
from .shed_config import ShedConfig
from .shed_phases import GOODPUT_RULE, PHASE_RULE, PHASES, phase_block, run_block
from .shed_replicas import POLICY_RULES, SHED_RULE, run_shed
from .shed_schedule import LOAD_RULE, offered_arrivals

KIND = "load_shedding"
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "replica_model": True,
    "balancer_model": True,
    "admission_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "production_claim": False,
    "statement": (
        "The replicas, the round-robin balancer and the admission policies are "
        "a model. A rejected request costs no replica time and gets no retry. "
        "The wait limit sees the exact backlog of each replica. The arrivals are "
        "open-loop and do not slow down when requests are rejected. The service "
        "times are seeded draws from the recorded end-to-end latencies of one "
        "side of the Day 87 serve-load run on one Apple host."
    ),
}


def policy_specs(config: ShedConfig) -> tuple[tuple[str, int | None], ...]:
    """Each policy and its limit, in report order."""

    return (
        ("admit-all", None),
        *(("bounded-queue", bound) for bound in config.queue_bounds),
        *(("global-limit", limit) for limit in config.global_limits),
        ("wait-limit", config.slo_ns),
    )


def shed_row(
    config: ShedConfig,
    load: str,
    samples: tuple[int, ...],
    services: tuple[int, ...],
) -> dict[str, object]:
    """The row of one offered load."""

    p, arrivals = offered_arrivals(
        config.seed,
        config.requests,
        config.slot_ns,
        Fraction(load),
        config.replicas,
        samples,
    )
    average = mean(samples)
    policies = []
    for policy, limit in policy_specs(config):
        run = run_shed(
            arrivals,
            services,
            config.replicas,
            policy,
            limit=limit,
            mean_service=average if policy == "wait-limit" else None,
        )
        policies.append(
            {
                "policy": policy,
                "limit": limit,
                **run_block(run, config.slo_ns, config.percentiles),
                "phases": [
                    phase_block(run, name, config.percentiles) for name in PHASES
                ],
            }
        )
    return {
        "load": load,
        "slot_probability": f"{p.numerator}/{p.denominator}",
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "policies": policies,
    }


def build_report(config: ShedConfig, payload: bytes) -> dict[str, object]:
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
            "load": LOAD_RULE,
            "shed": SHED_RULE,
            "policies": dict(POLICY_RULES),
            "goodput": GOODPUT_RULE,
            "phase": PHASE_RULE,
            "percentile": NEAREST_RANK_RULE,
        },
        "service": {
            "samples": len(samples),
            "sample_mean_ns": decimal_text(mean(samples), 1),
            "sample_max_ns": max(samples),
            "drawn_mean_ns": decimal_text(mean(services), 1),
            "percentiles": [
                {"percentile": item, "service_ns": nearest_rank(services, item)}
                for item in config.percentiles
            ],
        },
        "rows": [shed_row(config, load, samples, services) for load in config.loads],
    }


def sealed_report(config: ShedConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def policy_label(item: dict[str, object]) -> str:
    """The policy name, with its limit if it has one."""

    if item["limit"] is None:
        return str(item["policy"])
    return f"{item['policy']}:{item['limit']}"


def summary_lines(report: dict[str, object]) -> list[str]:
    """For each load, one line of reject rates, goodputs and p99 sojourns.

    The seal comes last.
    """

    lines = []
    for row in report["rows"]:
        items = row["policies"]
        tail = items[0]["percentiles"][-1]["percentile"]
        for field, text in (
            ("reject_rate", "reject_rate"),
            ("goodput_per_s", "goodput_per_s"),
        ):
            values = " ".join(f"{policy_label(item)}={item[field]}" for item in items)
            lines.append(f"load={row['load']} {text} {values}")
        values = " ".join(
            f"{policy_label(item)}={item['percentiles'][-1]['sojourn_ns']}"
            for item in items
        )
        lines.append(f"load={row['load']} p{tail}_sojourn_ns {values}")
    lines.append(
        f"shed={report[DIGEST_FIELD]} rows={len(report['rows'])} "
        f"requests={report['config']['requests']} "
        f"replicas={report['config']['replicas']} "
        f"policies={len(report['rows'][0]['policies'])} new_measurement=false"
    )
    return lines
