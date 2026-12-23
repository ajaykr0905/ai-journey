"""The sealed report of the replica speeds lab.

For each fleet and each load of the fleet, the report draws the open-loop
arrivals and sends the same requests to the replicas with each policy. For
each policy it gives:

- the mean wait, the mean sojourn time and the count of requests that
  waited,
- the most requests that one replica held,
- the request count and the total work of each replica,
- the nearest-rank percentiles of the wait and the sojourn time, with a
  mark on each percentile that is only the maximum.

Each row also gives the capacity and the weights of the fleet, the load of
each replica and the mean wait of the equal and the weighted split model,
and the policy with the least mean sojourn time. The model gives no wait
for a split that puts a replica at a load of 1 or more.

The report makes no new measurement: the replicas and their factors are a
model, and the service times are seeded draws from recorded samples.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_draws import DRAW_RULE, arrival_times
from .arrivals_load import mean
from .dispatch_draws import CHOICE_RULE, SAMPLE_RULE
from .dispatch_services import service_samples, service_times
from .latency_tails_quantiles import NEAREST_RANK_RULE, is_maximum, nearest_rank
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report
from .speeds_config import SpeedsConfig
from .speeds_fleet import FLEET_RULE, capacity, weights
from .speeds_model import (
    MODEL_RULE,
    SPLITS,
    probability_for_load,
    replica_loads,
    split_mean_wait,
)
from .speeds_replicas import POLICIES, POLICY_RULES, SPEEDS_RULE, run_speeds

KIND = "replica_speeds"
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "replica_model": True,
    "speed_factors_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "production_claim": False,
    "statement": (
        "The replicas and their slowdown factors are a model. Each replica "
        "serves one request at a time, and a slow replica takes a fixed "
        "multiple of the service time. The service times are seeded draws "
        "from the recorded end-to-end latencies of one side of the Day 87 "
        "serve-load run on one Apple host. Real replicas of unequal speed do "
        "not slow down each request by one fixed factor."
    ),
}


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _wait_text(value: Fraction | None) -> str | None:
    return None if value is None else decimal_text(value, 1)


def _block(
    waits: tuple[int, ...], sojourns: tuple[int, ...], percentiles: tuple[str, ...]
) -> dict[str, object]:
    return {
        "mean_wait_ns": decimal_text(Fraction(sum(waits), len(waits)), 1),
        "mean_sojourn_ns": decimal_text(Fraction(sum(sojourns), len(sojourns)), 1),
        "waited": sum(1 for wait in waits if wait > 0),
        "percentiles": [
            {
                "percentile": item,
                "is_maximum": is_maximum(len(waits), item),
                "wait_ns": nearest_rank(waits, item),
                "sojourn_ns": nearest_rank(sojourns, item),
            }
            for item in percentiles
        ],
    }


def speeds_row(
    config: SpeedsConfig,
    fleet: tuple[int, ...],
    load: str,
    samples: tuple[int, ...],
    services: tuple[int, ...],
) -> dict[str, object]:
    """The row of one fleet and one load of the fleet."""

    p = probability_for_load(Fraction(load), fleet, config.slot_ns, samples)
    arrivals = arrival_times(config.seed, config.requests, config.slot_ns, p)
    policies, sojourn_sums = [], []
    for policy in POLICIES:
        run = run_speeds(arrivals, services, fleet, policy, seed=config.seed)
        policies.append(
            {
                "policy": policy,
                **_block(run.waits, run.sojourns, config.percentiles),
                "max_in_replica": max(run.in_replica) + 1,
                "requests_per_replica": list(run.per_replica),
                "busy_ns": list(run.busy_ns),
            }
        )
        sojourn_sums.append(sum(run.sojourns))
    model = {}
    for split in SPLITS:
        loads = replica_loads(p, config.slot_ns, samples, fleet, split)
        wait = split_mean_wait(p, config.slot_ns, samples, fleet, split)
        model[split] = {
            "replica_loads": [decimal_text(item, 6) for item in loads],
            "mean_wait_ns": _wait_text(wait),
        }
    return {
        "fleet": list(fleet),
        "capacity": _fraction(capacity(fleet)),
        "weights": list(weights(fleet)),
        "load": load,
        "slot_probability": _fraction(p),
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "model": model,
        "policies": policies,
        "least_mean_sojourn": POLICIES[sojourn_sums.index(min(sojourn_sums))],
    }


def build_report(config: SpeedsConfig, payload: bytes) -> dict[str, object]:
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
            "policies": dict(POLICY_RULES),
            "model": MODEL_RULE,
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
            speeds_row(config, fleet, load, samples, services)
            for fleet in config.fleets
            for load in config.loads
        ],
    }


def sealed_report(config: SpeedsConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def fleet_text(fleet: list[int]) -> str:
    """A fleet as its factors joined by hyphens, as ``1-1-1-2``."""

    return "-".join(str(factor) for factor in fleet)


def summary_lines(report: dict[str, object]) -> list[str]:
    """For each row, one mean-wait line and one tail line. The seal comes last."""

    lines = []
    for row in report["rows"]:
        head = f"fleet={fleet_text(row['fleet'])} load={row['load']}"
        waits = " ".join(
            f"{item['policy']}={item['mean_wait_ns']}" for item in row["policies"]
        )
        models = " ".join(
            f"{split}_model={row['model'][split]['mean_wait_ns'] or 'unstable'}"
            for split in SPLITS
        )
        lines.append(f"speeds {head} mean_wait_ns {waits} {models}")
        tail = row["policies"][0]["percentiles"][-1]["percentile"]
        sojourns = " ".join(
            f"{item['policy']}={item['percentiles'][-1]['sojourn_ns']}"
            for item in row["policies"]
        )
        lines.append(
            f"tail {head} p{tail} sojourn_ns {sojourns} "
            f"least_mean_sojourn={row['least_mean_sojourn']}"
        )
    unstable = sum(
        row["model"]["equal"]["mean_wait_ns"] is None for row in report["rows"]
    )
    lines.append(
        f"speeds={report[DIGEST_FIELD]} rows={len(report['rows'])} "
        f"requests={report['config']['requests']} policies={len(POLICIES)} "
        f"unstable_equal_splits={unstable} new_measurement=false"
    )
    return lines
