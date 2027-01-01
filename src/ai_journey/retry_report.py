"""The sealed report of the retry storms lab.

For each base load, the report draws the open-loop arrivals of a fleet of
equal replicas at that load, and adds the pulse copies. It sends the same
requests with each retry policy. Each policy block gives the attempts, the
amplification, the success rate, the first-try successes, the busy and
the wasted work and the latency percentiles for the whole run, then the
same numbers for the phases before, in and after the pulse, and then the
recovery time after the pulse.

The report makes no new measurement: the replicas, the pulse, the client,
its timeout and its retries are a model, and the service times are seeded
draws from recorded samples.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_draws import DRAW_RULE, arrival_times
from .arrivals_load import mean
from .dispatch_draws import SAMPLE_RULE, sample_index
from .dispatch_services import service_samples
from .latency_tails_quantiles import NEAREST_RANK_RULE, nearest_rank
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report
from .retry_config import RetryConfig
from .retry_phases import BLOCK_RULE, PHASE_RULE, by_request, phase_blocks, run_block
from .retry_policies import POLICIES, POLICY_RULES
from .retry_pulse import PULSE_RULE, pulse_requests
from .retry_recovery import RECOVERY_RULE, recovery_ns
from .retry_replicas import EVENT_RULE, FLEET_RULE, run_retry
from .speeds_model import probability_for_load

KIND = "retry_storms"
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "replica_model": True,
    "pulse_model": True,
    "client_model": True,
    "retry_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "production_claim": False,
    "statement": (
        "The replicas, the pulse, the client, its timeout and its retries are "
        "a model. The replicas are equal FIFO servers with no cancel, the "
        "balancer sees each attempt at once, and a retry does the same work "
        "as its first try. The service times are seeded draws from the "
        "recorded end-to-end latencies of one side of the Day 87 serve-load "
        "run on one Apple host."
    ),
}


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def retry_row(
    config: RetryConfig, load: str, samples: tuple[int, ...]
) -> dict[str, object]:
    """The row of one base load."""

    fleet = (1,) * config.replicas
    p = probability_for_load(Fraction(load), fleet, config.slot_ns, samples)
    arrivals = arrival_times(config.seed, config.requests, config.slot_ns, p)
    requests = pulse_requests(arrivals, config.pulse)
    services = tuple(
        samples[sample_index(config.seed, index, len(samples))]
        for index in range(len(requests.times))
    )
    policies = []
    for policy in POLICIES:
        run = run_retry(
            requests.times,
            services,
            config.replicas,
            config.timeout_ns,
            config.max_retries,
            policy,
            seed=config.seed,
            backoff=config.backoff,
            ratio=config.ratio,
        )
        recovery = recovery_ns(by_request(run), requests, config.recovery_run)
        policies.append(
            {
                "policy": policy,
                **run_block(run, requests.times, config.percentiles),
                "phases": phase_blocks(run, requests, config.percentiles),
                "recovered": recovery is not None,
                "recovery_ns": recovery,
            }
        )
    return {
        "load": load,
        "pulse_load": decimal_text(config.pulse.copies * Fraction(load), 3),
        "retry_load": decimal_text((config.max_retries + 1) * Fraction(load), 3),
        "slot_probability": _fraction(p),
        "requests": len(requests.times),
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "pulse_start_ns": requests.start_ns,
        "pulse_end_ns": requests.end_ns,
        "after_span_ns": arrivals[-1] - requests.end_ns,
        "policies": policies,
    }


def build_report(config: RetryConfig, payload: bytes) -> dict[str, object]:
    """Every row of the report, before the seal."""

    samples = service_samples(config, payload)
    services = tuple(
        samples[sample_index(config.seed, index, len(samples))]
        for index in range(config.requests)
    )
    return {
        "schema_version": 1,
        "kind": KIND,
        "config": config.to_mapping(),
        "config_sha256": config.config_sha256,
        "evidence_boundary": dict(EVIDENCE_BOUNDARY),
        "rules": {
            "arrivals": DRAW_RULE,
            "service": SAMPLE_RULE,
            "pulse": PULSE_RULE,
            "fleet": FLEET_RULE,
            "events": EVENT_RULE,
            "policies": dict(POLICY_RULES),
            "block": BLOCK_RULE,
            "phase": PHASE_RULE,
            "recovery": RECOVERY_RULE,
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
        "rows": [retry_row(config, load, samples) for load in config.loads],
    }


def sealed_report(config: RetryConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def _recovery_text(value: int | None) -> str:
    return "none" if value is None else str(value)


def summary_lines(report: dict[str, object]) -> list[str]:
    """One line for each load and policy, then the seal last.

    Each line gives the amplification, the success rate and the wasted
    share of the whole run, the same numbers after the pulse, and the
    recovery time, or ``none`` if the fleet does not recover in the run.
    """

    lines = []
    for row in report["rows"]:
        for item in row["policies"]:
            after = item["phases"][-1]
            lines.append(
                f"load={row['load']} policy={item['policy']} "
                f"amplification={item['amplification']} "
                f"success_rate={item['success_rate']} "
                f"wasted_share={item['wasted_share']} "
                f"after_amplification={after['amplification']} "
                f"after_success_rate={after['success_rate']} "
                f"recovery_ns={_recovery_text(item['recovery_ns'])}"
            )
    lines.append(
        f"retry={report[DIGEST_FIELD]} rows={len(report['rows'])} "
        f"requests={report['config']['requests']} policies={len(POLICIES)} "
        "new_measurement=false"
    )
    return lines
