"""The verdict of each plan step at each point, and the share of the bandwidth ceiling.

For each timing point the section gives each side's median time for one
call with its IQR, its effective KV bandwidth (compulsory bytes over the
median sample) with the range from the IQR of its samples, its modeled
GB/s, and the fraction of the Day 74 bandwidth ceiling for both. It then
gives, for each step of the plan that names the batch size of the point,
the ratio of the first side to its base with the verdict of the Day 79
``RATIO_RULE``, and whether the verdict is one that the step predicted.

Each ratio compares two sides of one point of one run with the same calls
per sample, so it is the inverse ratio of their median sample times. The
config's ``min_faster_ratio`` is the declared 1.1 rule. The PyTorch side
names the call and the PyTorch version, never a kernel.
"""

from __future__ import annotations

from collections.abc import Mapping

from .metal_fused_speedup import RATIO_RULE, ratio_step
from .metal_paged_plan import PLAN, SIDES, TORCH_CALL
from .metal_paged_source import MetalPagedError

HYPOTHESIS_RULE = (
    "a prediction holds at a point of a batch size that the step names when the "
    "verdict of the first side over its base is one of the verdicts that the "
    "step predicted; a step makes no prediction at any other batch size"
)
FRACTION_RULE = (
    "effective GB/s of a side / the bandwidth ceiling, and modeled GB/s / the "
    "bandwidth ceiling; the ceiling comes from one separate Day 74 run on this "
    "host"
)


def vendor_label(torch_version: str) -> str:
    """Name the PyTorch side by its call and version, not by a kernel."""

    if not isinstance(torch_version, str) or not torch_version:
        raise MetalPagedError("the vendor label needs the PyTorch version")
    return f"{TORCH_CALL}, PyTorch {torch_version}"


def _rate(entry: Mapping[str, object], bandwidth: float) -> dict[str, object]:
    modeled = entry["modeled_gb_per_second"]
    return {
        "median_ns_per_call": entry["median_ns_per_call"],
        "iqr_ns_per_call": entry["iqr_ns_per_call"],
        "effective_gb_per_second": entry["effective_gb_per_second"],
        "iqr_effective_gb_per_second": list(entry["iqr_effective_gb_per_second"]),
        "modeled_gb_per_second": modeled,
        "effective_fraction_of_bandwidth": entry["effective_gb_per_second"] / bandwidth,
        "modeled_fraction_of_bandwidth": None
        if modeled is None
        else modeled / bandwidth,
    }


def _point(point: Mapping[str, object], bandwidth: float, minimum: float):
    sides = point["sides"]
    if set(sides) != set(SIDES):
        raise MetalPagedError("a point needs the five sides of the plan")
    steps = []
    for step in PLAN:
        if not step.applies(point["batch"]):
            continue
        verdict = ratio_step(sides[step.first], sides[step.base], minimum)
        steps.append(
            {
                "step": step.step,
                **verdict,
                "predicted": list(step.predicted),
                "held": verdict["verdict"] in step.predicted,
            }
        )
    return {
        "index": point["index"],
        "batch": point["batch"],
        "context": point["context"],
        "head_dim": point["head_dim"],
        "rates": {side: _rate(sides[side], bandwidth) for side in SIDES},
        "steps": steps,
    }


def speedup(
    points: list[Mapping[str, object]],
    bandwidth_gb_per_second: float,
    min_faster_ratio: float,
    torch_version: str,
) -> dict[str, object]:
    """Return the rules, every point's rows and the record of each hypothesis."""

    rows = [
        _point(point, bandwidth_gb_per_second, min_faster_ratio) for point in points
    ]
    hypotheses = []
    for step in PLAN:
        held, missed = [], []
        for row in rows:
            for entry in row["steps"]:
                if entry["step"] == step.step:
                    (held if entry["held"] else missed).append(row["index"])
        hypotheses.append(
            {
                "step": step.step,
                "batches": list(step.batches),
                "predicted": list(step.predicted),
                "held_at": held,
                "missed_at": missed,
            }
        )
    return {
        "vendor": vendor_label(torch_version),
        "ratio_rule": RATIO_RULE,
        "hypothesis_rule": HYPOTHESIS_RULE,
        "fraction_rule": FRACTION_RULE,
        "min_faster_ratio": min_faster_ratio,
        "bandwidth_gb_per_second": bandwidth_gb_per_second,
        "points": rows,
        "hypotheses": hypotheses,
    }
