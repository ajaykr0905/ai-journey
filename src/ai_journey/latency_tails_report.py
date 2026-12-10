"""Build the sealed tail latency report of one Day 87 serve-load report.

Each side also gives its goodput: the requests whose TTFT and TPOT both
meet the declared targets of the config. For each side and metric, the
report gives the sample count, then for each
percentile of the config: the nearest-rank value, the linear interpolation
value for comparison, whether the nearest-rank value is the largest sample,
and the distribution-free interval at the config level, or null when the
sample has none. A plan table follows for later load tests.

The report holds no host, clock or time of its own. Its source is bound by
the SHA-256 of the source file bytes. ``report_sha256`` is the SHA-256 of
the canonical JSON of all other fields, as in the earlier labs.
"""

from __future__ import annotations

from fractions import Fraction
from hashlib import sha256

from .kernel_launch_io import loads_strict
from .kernel_launch_plan import KernelLaunchError
from .latency_tails_config import LatencyTailsConfig
from .latency_tails_interval import INTERVAL_RULE, rank_interval
from .latency_tails_plan import PLAN_RULE, plan_rows
from .latency_tails_quantiles import (
    LINEAR_RULE,
    NEAREST_RANK_RULE,
    LatencyTailsError,
    is_maximum,
    linear_percentile,
    nearest_rank,
    nearest_rank_index,
    samples,
)
from .latency_tails_samples import side_samples
from .memory_access_report import DIGEST_FIELD, seal_report

KIND = "latency_tails"
SOURCE_LIMIT = 4 * 1024 * 1024
EVIDENCE_BOUNDARY = {
    "statement": (
        "These tails come from the recorded Day 87 serve-load run of a seeded, "
        "untrained decoder on one Apple host, on the CPU and on the Apple GPU. "
        "Each side has 24 samples. The intervals assume independent samples, "
        "but requests in one batch share their ticks."
    ),
    "new_measurement": False,
    "independent_samples_assumed": True,
    "gpu_nvidia": False,
    "vllm": False,
    "sglang": False,
    "production_claim": False,
}


def decimal_text(value: Fraction, places: int = 6) -> str:
    """A fraction in [0, 1] as a decimal string, rounded half up."""

    scaled = (value * 10**places * 2 + 1) // 2
    whole, part = divmod(int(scaled), 10**places)
    return f"{whole}.{part:0{places}d}"


def fraction_text(value: Fraction) -> str:
    """A nonnegative fraction of nanoseconds as a decimal string with 3 places."""

    scaled = (value * 2000 + 1) // 2
    whole, part = divmod(int(scaled), 1000)
    return f"{whole}.{part:03d}"


def tail_rows(values: list[int], config: LatencyTailsConfig) -> dict[str, object]:
    ordered = samples(values)
    count = len(ordered)
    rows = []
    for p in config.percentiles:
        ranks = rank_interval(count, p, config.level)
        rows.append(
            {
                "percentile": p,
                "value_ns": ordered[nearest_rank_index(count, p)],
                "linear_ns": fraction_text(linear_percentile(ordered, p)),
                "is_maximum": is_maximum(count, p),
                "interval_ns": (
                    [ordered[ranks.lower_rank - 1], ordered[ranks.upper_rank - 1]]
                    if ranks.available
                    else None
                ),
                "coverage": decimal_text(ranks.coverage) if ranks.available else None,
            }
        )
    return {"count": count, "max_ns": ordered[-1], "percentiles": rows}


def goodput(
    pooled: dict[str, list[int]], config: LatencyTailsConfig
) -> dict[str, object]:
    """The requests that meet both declared targets, as a count and a share."""

    pairs = list(zip(pooled["ttft_ns"], pooled["tpot_ns"], strict=True))
    met = sum(
        ttft <= config.slo_ttft_ns and tpot <= config.slo_tpot_ns
        for ttft, tpot in pairs
    )
    return {
        "met": met,
        "requests": len(pairs),
        "fraction": decimal_text(Fraction(met, len(pairs))),
    }


SEGMENT_RULE = (
    "split = nearest-rank p50 of the prompt lengths of the samples; a sample is "
    "short when its prompt has at most split tokens, else long; each segment "
    "gives its count and the nearest-rank p50 and p90 of its TTFT"
)


def segments(pooled: dict[str, list[int]]) -> dict[str, object]:
    """TTFT by prompt length: the short and the long half of the mix."""

    lengths = pooled["prompt_tokens"]
    split = nearest_rank(lengths, 50)
    result: dict[str, object] = {"split_tokens": split}
    for name, keep in (("short", lambda n: n <= split), ("long", lambda n: n > split)):
        values = [t for t, n in zip(pooled["ttft_ns"], lengths, strict=True) if keep(n)]
        result[name] = {
            "count": len(values),
            "ttft_p50_ns": nearest_rank(values, 50),
            "ttft_p90_ns": nearest_rank(values, 90),
        }
    return result


def read_source(payload: bytes, config: LatencyTailsConfig) -> dict:
    """The decoded source report, after a check of its file SHA-256."""

    if sha256(payload).hexdigest() != config.source_sha256:
        raise LatencyTailsError("the source file does not match the config SHA-256")
    try:
        value = loads_strict(payload, label="source report")
    except KernelLaunchError as error:
        raise LatencyTailsError(str(error)) from error
    if type(value) is not dict:
        raise LatencyTailsError("the source report must be a JSON object")
    return value


def build_report(config: LatencyTailsConfig, payload: bytes) -> dict[str, object]:
    """The unsealed report of one source file."""

    source = read_source(payload, config)
    pooled = side_samples(source)
    sides = []
    for side in source["sides"]:
        sides.append(
            {
                "side": side["side"],
                "device": side["device"],
                "batch_size": side["batch_size"],
                "metrics": {
                    name: tail_rows(pooled[side["side"]][name], config)
                    for name in config.metrics
                },
                "goodput": goodput(pooled[side["side"]], config),
                "segments": segments(pooled[side["side"]]),
            }
        )
    requests = source["mix"]["requests"]
    return {
        "schema_version": 1,
        "kind": KIND,
        "config": config.to_mapping(),
        "config_sha256": config.config_sha256,
        "source": {
            "path": config.source_path,
            "file_sha256": config.source_sha256,
            "report_sha256": source[DIGEST_FIELD],
            "kind": source["kind"],
            "requests_per_pass": requests,
        },
        "rules": {
            "percentile": NEAREST_RANK_RULE,
            "linear": LINEAR_RULE,
            "segment": SEGMENT_RULE,
            "interval": INTERVAL_RULE,
            "plan": PLAN_RULE,
        },
        "sides": sides,
        "plan": plan_rows(config.plan_percentiles, config.plan_levels, requests),
        "evidence_boundary": EVIDENCE_BOUNDARY,
    }


def sealed_report(config: LatencyTailsConfig, payload: bytes) -> dict[str, object]:
    return seal_report(build_report(config, payload))


def summary_lines(report: dict[str, object]) -> list[str]:
    """Short lines for a terminal: one per side and metric, then the totals."""

    lines = []
    tails = maxima = missing = 0
    for side in report["sides"]:
        for name, metric in side["metrics"].items():
            parts = []
            for row in metric["percentiles"]:
                tails += 1
                maxima += row["is_maximum"]
                missing += row["interval_ns"] is None
                mark = "max" if row["is_maximum"] else "ok"
                parts.append(f"p{row['percentile']}={row['value_ns']}:{mark}")
            lines.append(
                f"tails side={side['side']} metric={name} n={metric['count']} "
                + " ".join(parts)
            )
    level = report["config"]["level"]
    p99 = next(
        row
        for row in report["plan"]
        if row["percentile"] == "99" and row["level"] == level
    )
    lines.append(
        f"plan p99 level={level} below_maximum={p99['below_maximum']} "
        f"with_interval={p99['with_interval']} passes={p99['passes']}"
    )
    lines.append(
        f"latency_tails={report[DIGEST_FIELD]} tails={tails} maximum={maxima} "
        f"no_interval={missing} new_measurement=false"
    )
    return lines
