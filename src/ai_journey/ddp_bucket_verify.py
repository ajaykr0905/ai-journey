"""Verify a Day 84 report on the CPU, without torch, and reject tampered fields.

The verifier rebuilds every field that follows from others: the config and
its digest, each simulator prediction and check comparison from the
recorded parameter lists and ready orders, the bucket bytes of every timed
point from the gpt2 ready order of the check, each analytic parameter list,
every derived scaling number from the raw samples, the correctness
agreement, plan and bound, the summary and the seal. It refuses any unknown,
missing or changed field.

It cannot recompute what torch and the host reported: the raw samples, the
bucket layouts, ready orders and logger fields, the correctness errors and
fingerprints, the load averages and the environment. It checks their form,
their agreement and their bounds. A report that someone fabricates and
reseals with consistent fields therefore passes; the seal is not a
signature. ``NOT_RECOMPUTED`` in the report states the same limits.
"""

from __future__ import annotations

from .ddp_bucket_analysis import derive_scaling, load_triple
from .ddp_bucket_check import check_sweep_layouts, compare_cases
from .ddp_bucket_config import DdpBucketConfig, config_from_mapping
from .ddp_bucket_report import (
    LOAD_AVERAGE_SOURCE,
    MEASUREMENT_BOUNDARY,
    MEASUREMENT_LABEL,
    NOT_RECOMPUTED,
    RECOMPUTED,
    REPORT_DIGEST_FIELD,
    REPORT_KIND,
    REPORT_SCHEMA_VERSION,
    STEP_RULE,
    SYNTHETIC_BOUNDARY,
    SYNTHETIC_LABEL,
    report_summary,
)
from .ddp_bucket_sim import (
    DEFAULT_BUCKET_CAP_MB,
    DEFAULT_FIRST_BUCKET_BYTES,
    MODELED_TORCH,
    SOURCES,
    UNMODELED,
    DdpBucketError,
    same_json,
)
from .memory_access_benchmark import PERCENTILE_METHOD, TIMER
from .memory_access_report import report_digest

_TOP = {
    "schema_version",
    "kind",
    "label",
    "measured",
    "config",
    "config_sha256",
    "environment",
    "host_load",
    "timer",
    "percentile_method",
    "step_rule",
    "simulator",
    "check",
    "scaling",
    "boundary",
    "recomputed",
    "not_recomputed",
    "summary",
    REPORT_DIGEST_FIELD,
}
_ENVIRONMENT = {
    "python_version": str,
    "python_implementation": str,
    "torch_version": str,
    "platform_system": str,
    "platform_machine": str,
    "logical_cpus": int,
    "torch_threads_per_rank": int,
    "backend": str,
    "device": str,
}


class DdpBucketVerificationError(DdpBucketError):
    """A Day 84 report was read but failed verification."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DdpBucketVerificationError(message)


def verify_report(
    report: object, *, config: DdpBucketConfig | None = None
) -> dict[str, object]:
    """Return the report's summary with its digest, or raise the error.

    ``config``, when given, is the config that the report must come from.
    """

    try:
        return _verify(report, config)
    except DdpBucketVerificationError:
        raise
    except (
        DdpBucketError,
        AttributeError,
        IndexError,
        KeyError,
        OverflowError,
        TypeError,
        ValueError,
        ZeroDivisionError,
    ) as error:
        raise DdpBucketVerificationError(
            f"report fields are malformed: {error}"
        ) from error


def _verify(report: object, expected: DdpBucketConfig | None) -> dict[str, object]:
    _require(type(report) is dict and set(report) == _TOP, "report fields do not match")
    _require(
        report[REPORT_DIGEST_FIELD] == report_digest(report),
        "report digest does not match its content",
    )
    _require(
        report["schema_version"] == REPORT_SCHEMA_VERSION
        and type(report["schema_version"]) is int
        and report["kind"] == REPORT_KIND,
        "report schema or kind is not Day 84",
    )
    measured = report["measured"]
    _require(type(measured) is bool, "measured must be a boolean")
    _require(
        same_json(
            [report["label"], report["boundary"]],
            [MEASUREMENT_LABEL, MEASUREMENT_BOUNDARY]
            if measured
            else [SYNTHETIC_LABEL, SYNTHETIC_BOUNDARY],
        ),
        "label, measured flag and boundary disagree",
    )
    config = config_from_mapping(report["config"])
    _require(
        same_json(config.to_mapping(), report["config"])
        and config.sha256 == report["config_sha256"],
        "config digest does not match the config",
    )
    if expected is not None:
        _require(expected.sha256 == config.sha256, "report comes from another config")
    _require(
        same_json(
            [
                report["timer"],
                report["percentile_method"],
                report["step_rule"],
                report["recomputed"],
                report["not_recomputed"],
            ],
            [TIMER, PERCENTILE_METHOD, STEP_RULE, RECOMPUTED, NOT_RECOMPUTED],
        ),
        "report rules or limits were changed",
    )
    _require(
        same_json(
            report["simulator"],
            {
                "modeled_torch": MODELED_TORCH,
                "default_bucket_cap_mb": DEFAULT_BUCKET_CAP_MB,
                "default_first_bucket_bytes": DEFAULT_FIRST_BUCKET_BYTES,
                "sources": SOURCES,
                "unmodeled": UNMODELED,
            },
        ),
        "simulator sources or limits were changed",
    )
    load = report["host_load"]
    _require(
        type(load) is dict
        and set(load) == {"source", "before", "after"}
        and load["source"] == LOAD_AVERAGE_SOURCE,
        "host load fields do not match",
    )
    load_triple(load["before"], "load before")
    load_triple(load["after"], "load after")
    environment = report["environment"]
    _require(
        type(environment) is dict
        and set(environment) == set(_ENVIRONMENT)
        and all(type(environment[key]) is kind for key, kind in _ENVIRONMENT.items())
        and (
            environment["torch_threads_per_rank"],
            environment["backend"],
            environment["device"],
        )
        == (1, "gloo", "cpu")
        and environment["logical_cpus"] >= 0,
        "environment fields do not match",
    )
    check = report["check"]
    _require(
        type(check) is dict
        and set(check)
        == {"world_size", "torch_version", "cases", "comparisons", "summary"}
        and same_json(check["world_size"], config.check.world_size)
        and check["torch_version"] == environment["torch_version"],
        "check fields do not match",
    )
    comparisons, summary = compare_cases(check["cases"], config)
    _require(
        same_json([check["comparisons"], check["summary"]], [comparisons, summary]),
        "check comparisons do not follow from the recorded readings",
    )
    scaling = report["scaling"]
    _require(
        type(scaling) is dict
        and set(scaling)
        == {
            "launches",
            "points",
            "allreduce_full",
            "efficiency",
            "correctness",
            "summary",
        },
        "scaling fields do not match",
    )
    derived = derive_scaling(config, scaling["launches"])
    _require(
        same_json(
            {key: value for key, value in scaling.items() if key != "launches"},
            derived,
        ),
        "scaling numbers do not follow from the raw samples",
    )
    try:
        check_sweep_layouts(config, check["cases"], scaling["launches"])
    except DdpBucketError as error:
        raise DdpBucketVerificationError(str(error)) from error
    _require(
        all(
            output["torch_version"] == environment["torch_version"]
            for launch in scaling["launches"]
            for output in launch["ranks"]
        ),
        "a rank ran another torch than the report names",
    )
    _require(
        same_json(report["summary"], report_summary(report)), "summary does not match"
    )
    return {**report["summary"], "report_sha256": report[REPORT_DIGEST_FIELD]}
