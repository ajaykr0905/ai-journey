"""The sealed report of the replica dispatch lab.

For each replica count and each load of a replica, the report draws the
open-loop arrivals and sends the same requests to the replicas with each
dispatch policy, and to one central queue. For each policy it gives:

- the mean wait, the count of requests that waited and the most requests
  that one replica held,
- the request count of each replica,
- the nearest-rank percentiles of the wait and the sojourn time, with a
  mark on each percentile that is only the maximum.

Each row also gives the central queue with the same fields, the split and
central model waits, and a check that the least-work policy gave each
request the wait of the central queue.

Each row with two or more replicas also gives a stale block. For each
refresh period of the board, it gives the same fields for each stale and
counted policy, and the largest herd of one board period. With one
replica, each policy gives the same queue, so that row has no stale block.

The report makes no new measurement: the replicas are a model, and the
service times are seeded draws from recorded samples.
"""

from __future__ import annotations

from fractions import Fraction

from .arrivals_draws import DRAW_RULE, arrival_times
from .arrivals_load import mean
from .dispatch_central import CENTRAL_RULE, run_central
from .dispatch_config import DispatchConfig
from .dispatch_draws import CHOICE_RULE, SAMPLE_RULE
from .dispatch_load import (
    MODEL_RULE,
    central_mean_wait,
    erlang_c,
    offered_erlangs,
    probability_for_load,
    split_mean_wait,
)
from .dispatch_replicas import DISPATCH_RULE, POLICIES, POLICY_RULES, run_dispatch
from .dispatch_services import service_samples, service_times
from .dispatch_stale import BOARD_RULE, STALE_POLICIES, STALE_POLICY_RULES, run_stale
from .latency_tails_quantiles import NEAREST_RANK_RULE, is_maximum, nearest_rank
from .matmul_model_traffic import decimal_text
from .memory_access_report import DIGEST_FIELD, seal_report

KIND = "replica_dispatch"
EVIDENCE_BOUNDARY = {
    "new_measurement": False,
    "server_ran": False,
    "replica_model": True,
    "service_times_recorded": True,
    "gpu_nvidia": False,
    "vllm": False,
    "production_claim": False,
    "statement": (
        "The replicas are a model. Each replica serves one request at a time, "
        "and the service times are seeded draws from the recorded end-to-end "
        "latencies of one side of the Day 87 serve-load run on one Apple host. "
        "The stale board reads the replicas at fixed periods. A real load "
        "balancer reads at other times and adds its own delay, and real "
        "replicas do not share one service time distribution."
    ),
}


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _percentiles(
    waits: tuple[int, ...], sojourns: tuple[int, ...], percentiles: tuple[str, ...]
) -> list[dict[str, object]]:
    return [
        {
            "percentile": item,
            "is_maximum": is_maximum(len(waits), item),
            "wait_ns": nearest_rank(waits, item),
            "sojourn_ns": nearest_rank(sojourns, item),
        }
        for item in percentiles
    ]


def _block(
    waits: tuple[int, ...], sojourns: tuple[int, ...], percentiles: tuple[str, ...]
) -> dict[str, object]:
    return {
        "mean_wait_ns": decimal_text(Fraction(sum(waits), len(waits)), 1),
        "waited": sum(1 for wait in waits if wait > 0),
        "percentiles": _percentiles(waits, sojourns, percentiles),
    }


def stale_blocks(
    config: DispatchConfig,
    replicas: int,
    arrivals: tuple[int, ...],
    services: tuple[int, ...],
) -> list[dict[str, object]]:
    """For each refresh period, each stale and counted policy of one row."""

    if replicas == 1:
        return []
    blocks = []
    for refresh in config.refresh_ns:
        policies = []
        for policy in STALE_POLICIES:
            stale = run_stale(
                arrivals, services, replicas, policy, refresh, seed=config.seed
            )
            run = stale.run
            policies.append(
                {
                    "policy": policy,
                    **_block(run.waits, run.sojourns, config.percentiles),
                    "max_in_replica": max(run.in_replica) + 1,
                    "largest_herd": stale.largest_herd,
                }
            )
        blocks.append({"refresh_ns": refresh, "policies": policies})
    return blocks


def dispatch_row(
    config: DispatchConfig,
    replicas: int,
    load: str,
    samples: tuple[int, ...],
    services: tuple[int, ...],
) -> dict[str, object]:
    """The row of one replica count and one load of each replica."""

    p = probability_for_load(Fraction(load), replicas, config.slot_ns, samples)
    arrivals = arrival_times(config.seed, config.requests, config.slot_ns, p)
    central = run_central(arrivals, services, replicas)
    policies = []
    for policy in POLICIES:
        run = run_dispatch(arrivals, services, replicas, policy, seed=config.seed)
        block = _block(run.waits, run.sojourns, config.percentiles)
        policies.append(
            {
                "policy": policy,
                **block,
                "max_in_replica": max(run.in_replica) + 1,
                "requests_per_replica": list(run.per_replica),
            }
        )
        if policy == "least-work":
            matches = run.waits == central.waits
    erlangs = offered_erlangs(p, config.slot_ns, samples)
    return {
        "replicas": replicas,
        "load": load,
        "slot_probability": _fraction(p),
        "offered_erlangs": decimal_text(erlangs, 6),
        "arrival_span_ns": arrivals[-1] - arrivals[0],
        "model": {
            "erlang_c": decimal_text(erlang_c(replicas, erlangs), 6),
            "split_mean_wait_ns": decimal_text(
                split_mean_wait(p, config.slot_ns, samples, replicas), 1
            ),
            "central_mean_wait_ns": decimal_text(
                central_mean_wait(p, config.slot_ns, samples, replicas), 1
            ),
        },
        "central": {
            **_block(central.waits, central.sojourns, config.percentiles),
            "max_in_system": max(central.in_system) + 1,
        },
        "least_work_matches_central": matches,
        "policies": policies,
        "stale": stale_blocks(config, replicas, arrivals, services),
    }


def build_report(config: DispatchConfig, payload: bytes) -> dict[str, object]:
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
            "dispatch": DISPATCH_RULE,
            "policies": dict(POLICY_RULES),
            "board": BOARD_RULE,
            "stale_policies": dict(STALE_POLICY_RULES),
            "central": CENTRAL_RULE,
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
            dispatch_row(config, replicas, load, samples, services)
            for replicas in config.replicas
            for load in config.loads
        ],
    }


def sealed_report(config: DispatchConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def summary_lines(report: dict[str, object]) -> list[str]:
    """For each row, one mean-wait line and one tail line.

    Then one stale line for each read period of each row with a stale block.
    The seal comes last.
    """

    lines = []
    for row in report["rows"]:
        head = f"replicas={row['replicas']} load={row['load']}"
        waits = " ".join(
            f"{item['policy']}={item['mean_wait_ns']}" for item in row["policies"]
        )
        model = row["model"]
        lines.append(
            f"dispatch {head} mean_wait_ns {waits} "
            f"central={row['central']['mean_wait_ns']} "
            f"split_model={model['split_mean_wait_ns']} "
            f"central_model={model['central_mean_wait_ns']}"
        )
        tail = row["central"]["percentiles"][-1]["percentile"]
        sojourns = " ".join(
            f"{item['policy']}={item['percentiles'][-1]['sojourn_ns']}"
            for item in row["policies"]
        )
        lines.append(
            f"tail {head} p{tail} sojourn_ns {sojourns} "
            f"central={row['central']['percentiles'][-1]['sojourn_ns']}"
        )
    for row in report["rows"]:
        for block in row["stale"]:
            waits = " ".join(
                f"{item['policy']}={item['mean_wait_ns']}" for item in block["policies"]
            )
            herds = "/".join(str(item["largest_herd"]) for item in block["policies"])
            lines.append(
                f"stale replicas={row['replicas']} load={row['load']} "
                f"refresh_ns={block['refresh_ns']} mean_wait_ns {waits} "
                f"largest_herd={herds}"
            )
    matches = sum(row["least_work_matches_central"] for row in report["rows"])
    lines.append(
        f"dispatch={report[DIGEST_FIELD]} rows={len(report['rows'])} "
        f"requests={report['config']['requests']} policies={len(POLICIES)} "
        f"least_work_matches_central={matches} new_measurement=false"
    )
    return lines
