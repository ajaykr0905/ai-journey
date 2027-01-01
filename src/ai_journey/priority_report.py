"""The sealed report of the priority classes lab.

For each load, the report draws the open-loop arrivals of the replica
speeds lab on a fleet of identical replicas. For each interactive share, it
draws the class of each request and sends the same requests with the FIFO
policy, the strict priority of the interactive class and the weighted fair
policy with each weight. Each policy block gives the class blocks of the
interactive class, the batch class and both classes. Each row then checks
the conservation law of the load-weighted mean wait over its policies.

The report makes no new measurement: the replicas, the classes, the queue
and the policies are a model, and the service times are seeded draws from
recorded samples.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_draws import DRAW_RULE, arrival_times
from .arrivals_load import mean
from .dispatch_draws import SAMPLE_RULE
from .dispatch_services import service_samples, service_times
from .latency_tails_quantiles import NEAREST_RANK_RULE, nearest_rank
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report
from .priority_classes import CLASS_RULE, CLASSES, INTERACTIVE, request_classes
from .priority_config import PriorityConfig
from .priority_conservation import CONSERVATION_RULE, conservation_block
from .priority_metrics import class_blocks
from .priority_queue import (
    FIFO,
    POLICY_RULES,
    QUEUE_RULE,
    STRICT,
    WEIGHTED,
    PriorityRun,
    label,
    run_priority,
)
from .speeds_fleet import FLEET_RULE
from .speeds_model import probability_for_load

KIND = "priority_classes"
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "replica_model": True,
    "class_model": True,
    "queue_model": True,
    "policy_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "production_claim": False,
    "statement": (
        "The replicas, the two request classes, the central queue and the "
        "policies are a model. Each replica is identical, each request runs to "
        "its end, and the queue sees the class of each request at its arrival. "
        "The class of a request does not change its service time. The service "
        "times are seeded draws from the recorded end-to-end latencies of one "
        "side of the Day 87 serve-load run on one Apple host."
    ),
}


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def policy_runs(
    config: PriorityConfig,
    arrivals: tuple[int, ...],
    services: tuple[int, ...],
    classes: tuple[str, ...],
) -> list[PriorityRun]:
    """The runs of one row: fifo, strict, then weighted for each weight."""

    runs = [
        run_priority(arrivals, services, classes, config.replicas, policy)
        for policy in (FIFO, STRICT)
    ]
    runs.extend(
        run_priority(arrivals, services, classes, config.replicas, WEIGHTED, weight)
        for weight in config.weights
    )
    return runs


def priority_row(
    config: PriorityConfig,
    load: str,
    share: int,
    samples: tuple[int, ...],
    services: tuple[int, ...],
) -> dict[str, object]:
    """The row of one load and one interactive share."""

    p = probability_for_load(Fraction(load), config.fleet, config.slot_ns, samples)
    arrivals = arrival_times(config.seed, config.requests, config.slot_ns, p)
    classes = request_classes(config.seed, config.requests, share)
    runs = policy_runs(config, arrivals, services, classes)
    return {
        "load": load,
        "share": share,
        "slot_probability": _fraction(p),
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "interactive_requests": classes.count(INTERACTIVE),
        "policies": [
            {
                "policy": label(run.policy, run.weight),
                "weight": run.weight,
                "classes": class_blocks(run, config.percentiles),
            }
            for run in runs
        ],
        "conservation": conservation_block(runs, Fraction(config.tolerance)),
    }


def build_report(config: PriorityConfig, payload: bytes) -> dict[str, object]:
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
            "class": CLASS_RULE,
            "queue": QUEUE_RULE,
            "policies": dict(POLICY_RULES),
            "conservation": CONSERVATION_RULE,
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
            priority_row(config, load, share, samples, services)
            for load in config.loads
            for share in config.shares
        ],
    }


def sealed_report(config: PriorityConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def _group(policy: dict[str, object], group: str) -> dict[str, object]:
    (found,) = [item for item in policy["classes"] if item["class"] == group]
    return found


def summary_lines(report: dict[str, object]) -> list[str]:
    """For each row, one line for each class and one conservation line.

    A class line gives the mean wait and the wait at the last percentile of
    each policy. The seal comes last.
    """

    lines = []
    for row in report["rows"]:
        head = f"load={row['load']} share={row['share']}"
        for group in CLASSES:
            means = " ".join(
                f"{item['policy']}={_group(item, group)['mean_wait_ns']}"
                for item in row["policies"]
            )
            tail = _group(row["policies"][0], group)["percentiles"][-1]["percentile"]
            tails = " ".join(
                f"{item['policy']}={_group(item, group)['percentiles'][-1]['wait_ns']}"
                for item in row["policies"]
            )
            lines.append(f"{group} {head} mean_wait_ns {means} p{tail}_wait_ns {tails}")
        check = row["conservation"]
        values = " ".join(
            f"{item['policy']}={item['value']}"
            for item in check["weighted_mean_wait_ns"]
        )
        lines.append(
            f"conservation {head} weighted_mean_wait_ns {values} "
            f"relative_spread={check['relative_spread']} "
            f"holds={str(check['holds']).lower()}"
        )
    rows = report["rows"]
    lines.append(
        f"priority={report[DIGEST_FIELD]} rows={len(rows)} "
        f"requests={report['config']['requests']} "
        f"shares={len(report['config']['shares'])} "
        f"policies={len(rows[0]['policies'])} "
        f"conserved={sum(1 for row in rows if row['conservation']['holds'])} "
        "new_measurement=false"
    )
    return lines
