"""Compare what real DDP built with what the simulator predicts, without torch.

A case is exact only when five readings agree with the simulator: the real
parameter list equals the analytic one, the plain-backward ready order
equals the order that DDP logged, the reducer's construction buckets and
the logged construction sizes equal the prediction, the reducer's final
buckets equal the prediction, and the logger's rebuild fields equal it too
(no rebuild at all when ``find_unused_parameters`` is true). The prediction
uses the observed ready order. The same cases are also predicted with the
textbook order (reverse registration) to show where autograd differs from it.
The gpt2 ready order of the check also predicts the bucket bytes of every
timed point of the sweep, which wraps the same model.
"""

from __future__ import annotations

from .ddp_bucket_config import DdpBucketConfig
from .ddp_bucket_models import MODEL_NAMES, parameter_specs
from .ddp_bucket_sim import (
    DdpBucketError,
    parameter_from_mapping,
    reverse_registration,
    same_json,
    simulate,
)

_CASE = {
    "model",
    "bucket_cap_mb",
    "find_unused_parameters",
    "parameters",
    "autograd_ready_order",
    "construction",
    "construction_logged_sizes",
    "final",
    "logged",
}
_BUCKET = {"index", "parameters", "size_bytes", "dtype"}
_LOGGED = {
    "bucket_cap_bytes",
    "bucket_sizes",
    "has_rebuilt_buckets",
    "rebuilt_bucket_sizes",
    "rebuilt_per_bucket_param_indices",
    "ready_order",
}
CHECKS = (
    "parameters_are_analytic",
    "ready_orders_agree",
    "construction_matches",
    "final_matches",
    "logger_matches",
)


def _ints(value: object, label: str) -> list[int]:
    if type(value) is not list or any(type(item) is not int for item in value):
        raise DdpBucketError(f"{label} must be a list of integers")
    return value


def _observed(buckets: object, label: str) -> list[tuple[list[int], int, str]]:
    if type(buckets) is not list or not buckets:
        raise DdpBucketError(f"{label} must be a nonempty bucket list")
    result = []
    for position, bucket in enumerate(buckets):
        if type(bucket) is not dict or set(bucket) != _BUCKET:
            raise DdpBucketError(f"{label} bucket fields do not match")
        if not same_json(bucket["index"], position) or type(bucket["dtype"]) is not str:
            raise DdpBucketError(f"{label} buckets must be numbered in order")
        result.append(
            (
                _ints(bucket["parameters"], f"{label} parameters"),
                _ints([bucket["size_bytes"]], f"{label} size")[0],
                bucket["dtype"],
            )
        )
    return result


def _view(buckets) -> list[tuple[list[int], int, str]]:
    return [
        (list(bucket.parameters), bucket.size_bytes, bucket.dtype) for bucket in buckets
    ]


def compare_case(case: object, config: DdpBucketConfig) -> dict[str, object]:
    """Predict one case from its parameters and ready order; name each match."""

    if type(case) is not dict or set(case) != _CASE:
        raise DdpBucketError("check case fields do not match")
    name, cap, search = (
        case["model"],
        case["bucket_cap_mb"],
        case["find_unused_parameters"],
    )
    if name not in MODEL_NAMES or type(search) is not bool:
        raise DdpBucketError("check case names an unknown model or setting")
    if cap not in config.check.bucket_caps_mb or type(cap) not in (int, type(None)):
        raise DdpBucketError("check case names a cap that the config does not")
    if type(case["parameters"]) is not list:
        raise DdpBucketError("check case parameters must be a list")
    specs = tuple(parameter_from_mapping(item) for item in case["parameters"])
    ready = tuple(_ints(case["autograd_ready_order"], "autograd_ready_order"))
    logged = case["logged"]
    if type(logged) is not dict or set(logged) != _LOGGED:
        raise DdpBucketError("logged fields do not match")
    predicted = simulate(
        specs, bucket_cap_mb=cap, find_unused_parameters=search, ready_order=ready
    )
    textbook = simulate(specs, bucket_cap_mb=cap, find_unused_parameters=search)
    construction = _observed(case["construction"], "construction")
    final = _observed(case["final"], "final")
    if search:
        rebuild_logged = (
            logged["has_rebuilt_buckets"] is False
            and logged["rebuilt_bucket_sizes"] is None
            and logged["rebuilt_per_bucket_param_indices"] is None
        )
    else:
        groups = logged["rebuilt_per_bucket_param_indices"]
        rebuild_logged = (
            logged["has_rebuilt_buckets"] is True
            and same_json(
                logged["rebuilt_bucket_sizes"],
                [bucket.size_bytes for bucket in predicted.rebuilt],
            )
            and type(groups) is list
            and [_ints(group, "logged indices") for group in groups]
            == [list(bucket.parameters) for bucket in predicted.rebuilt]
        )
    checks = {
        "parameters_are_analytic": specs == parameter_specs(name, config.model),
        "ready_orders_agree": list(ready)
        == _ints(logged["ready_order"], "logged ready order"),
        "construction_matches": construction == _view(predicted.construction)
        and _ints(case["construction_logged_sizes"], "logged sizes")
        == [bucket.size_bytes for bucket in predicted.construction],
        "final_matches": final == _view(predicted.final),
        "logger_matches": rebuild_logged
        and same_json(logged["bucket_cap_bytes"], predicted.capacity.bucket_bytes_cap)
        and same_json(logged["bucket_sizes"], case["construction_logged_sizes"]),
    }
    return {
        "model": name,
        "bucket_cap_mb": cap,
        "find_unused_parameters": search,
        "checks": checks,
        "exact": all(checks.values()),
        "ready_order_is_reverse_registration": ready
        == reverse_registration(len(specs)),
        "textbook_final_matches": final == _view(textbook.final),
        "final_bucket_count": len(predicted.final),
        "first_bucket_bytes": predicted.final[0].size_bytes,
    }


def check_summary(comparisons: list[dict[str, object]]) -> dict[str, object]:
    """Counts over all cases; the run and the verifier need every case exact."""

    return {
        "cases": len(comparisons),
        "exact_cases": sum(item["exact"] for item in comparisons),
        "models": sorted({item["model"] for item in comparisons}),
        "ready_order_not_reverse_registration": sorted(
            {
                item["model"]
                for item in comparisons
                if not item["ready_order_is_reverse_registration"]
            }
        ),
        "textbook_final_mismatches": sum(
            not item["textbook_final_matches"] for item in comparisons
        ),
    }


def compare_cases(
    cases: object, config: DdpBucketConfig
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Compare every planned case, in plan order, and require all of them exact."""

    planned = [
        (name, cap, search)
        for name in MODEL_NAMES
        for cap in config.check.bucket_caps_mb
        for search in (False, True)
    ]
    if type(cases) is not list or len(cases) != len(planned):
        raise DdpBucketError("the check must hold every planned case")
    comparisons = [compare_case(case, config) for case in cases]
    observed = [
        (item["model"], item["bucket_cap_mb"], item["find_unused_parameters"])
        for item in comparisons
    ]
    if observed != planned:
        raise DdpBucketError("check cases are not in plan order")
    summary = check_summary(comparisons)
    if summary["exact_cases"] != summary["cases"]:
        missed = next(item for item in comparisons if not item["exact"])
        raise DdpBucketError(
            "real DDP differs from the simulator for "
            f"{missed['model']} cap={missed['bucket_cap_mb']} "
            f"find_unused_parameters={missed['find_unused_parameters']}: "
            + ", ".join(key for key, value in missed["checks"].items() if not value)
        )
    return comparisons, summary


def sweep_layouts(cases: list[dict], config: DdpBucketConfig) -> dict[int, list[int]]:
    """The bucket bytes that each scaling cap must give the sweep model.

    The sweep wraps the check's gpt2 model, and its ready order does not
    depend on the cap, so the order that the check recorded predicts every
    timed layout too. Call this only on cases that ``compare_cases`` passed.
    """

    orders = {
        tuple(case["autograd_ready_order"]) for case in cases if case["model"] == "gpt2"
    }
    if len(orders) != 1:
        raise DdpBucketError("the gpt2 check cases must share one ready order")
    order = orders.pop()
    specs = parameter_specs("gpt2", config.model)
    return {
        cap: [
            bucket.size_bytes
            for bucket in simulate(specs, bucket_cap_mb=cap, ready_order=order).final
        ]
        for cap in config.scaling.bucket_caps_mb
    }


def check_sweep_layouts(
    config: DdpBucketConfig, cases: list[dict], launches: list[dict]
) -> None:
    """Require the predicted layout at every timed point of every rank.

    Call this after ``validate_launches``: a layout that the simulator does
    not predict means the timings came from buckets that the check never saw.
    """

    expected = sweep_layouts(cases, config)
    for launch in launches:
        for output in launch["ranks"]:
            for point in output["configurations"]:
                if point["bucket_bytes"] != expected[point["bucket_cap_mb"]]:
                    raise DdpBucketError(
                        "real DDP built a sweep layout that the simulator does not "
                        f"predict: world_size={launch['world_size']} "
                        f"round={launch['round']} cap={point['bucket_cap_mb']}"
                    )
