"""Independent verification of sealed Day 88 reports, on the CPU.

The verifier trusts no number in a report. It checks the field set, the fixed
evidence boundary and the SHA-256 seal, parses the embedded config, checks
each embedded reference against the digest that the config pins, and can
bind the report to a config file and the files that it references. Then it
recomputes each section with its own code instead of the lab's:

* E(k, alpha) and S(k, alpha, c) from the closed forms of the paper alone,
  without the Day 61 sums that the lab calls;
* every acceptance pattern with ``itertools.product``, the best k with its
  own search, and the break-even alpha with its own loop;
* both paper tables from the printed strings, with its own rounding test;
* every seeded draw from its own SHA-256 stream, uniform integers and
  Algorithm 1 loop, and every statistic of the draws;
* the output law of each sampling case from the closed form
  min(p, q) + (1 - beta) norm(max(0, p - q)), not from enumerated paths;
* every number of the cost model in fractions, from the raw values of the
  embedded Day 61 and Day 82 configs, with its own decimal rounding.

JSON types are compared strictly: an integer never matches a bool or a
float. The first field that differs is named. Last, the report must equal,
byte for byte, a fresh build of the lab code from its config and references.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import lcm
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_json_bytes, loads_strict, read_bounded
from .kernel_launch_verify import KernelLaunchVerificationError, _compare
from .spec_theory_config import SpecTheoryConfig, SpecTheoryError, parse_config
from .spec_theory_cost import OMITTED as COST_OMITTED
from .spec_theory_cost import RULE as COST_RULE
from .spec_theory_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    REPORT_KIND,
    SCHEMA_VERSION,
    build_report,
    rule_mapping,
    seal_report,
)

MAX_REPORT_BYTES = 4 * 1024 * 1024
# Pinned here independently of the modules that the build uses.
_LABEL = "ai-journey-spec-theory"
_PLACES = 6
_GIGA = 10**9
_TERA = 10**12
_ROLES = ("model_plan", "devices")
_VERDICTS = ("speculate", "decode", "does-not-fit")
_PROOFS = (
    "output_equals_target",
    "acceptance_equals_overlap",
    "overlap_equals_one_minus_distance",
    "residual_mass_equals_one_minus_acceptance",
)
_REPORT_FIELDS = {
    "schema_version",
    "kind",
    "config",
    "config_sha256",
    "references",
    "rules",
    "acceptance",
    "paper",
    "simulation",
    "sampling",
    "cost",
    "summary",
    "evidence_boundary",
    DIGEST_FIELD,
}


class SpecTheoryVerificationError(SpecTheoryError):
    """Raised when a report does not reproduce from its declared config."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpecTheoryVerificationError(message)


def _digest(value: object) -> str:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()


def _decimal(value: Fraction) -> str:
    scaled = round(value * 10**_PLACES)
    whole, part = divmod(abs(scaled), 10**_PLACES)
    return f"{'-' if scaled < 0 else ''}{whole}.{part:0{_PLACES}d}"


def _ratio(value: Fraction) -> dict[str, object]:
    value = Fraction(value)
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal": _decimal(value),
    }


def _ms(value: Fraction) -> dict[str, object]:
    return _ratio(value * 1000)


# The closed forms of the paper.


def _tokens(k: int, alpha: Fraction) -> Fraction:
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def _gain(k: int, alpha: Fraction, cost: Fraction) -> Fraction:
    return _tokens(k, alpha) / (k * cost + 1)


def _best(alpha: Fraction, cost: Fraction) -> dict[str, object]:
    best_k, best, k = 0, Fraction(1), 0
    while 1 / ((1 - alpha) * ((k + 1) * cost + 1)) > best:
        k += 1
        if _gain(k, alpha, cost) > best:
            best_k, best = k, _gain(k, alpha, cost)
    return {
        "draft_cost": _ratio(cost),
        "best_draft_tokens": best_k,
        "gain": _ratio(best),
        "searched_up_to": k,
        "speculation_pays": best_k > 0,
        "corollary_3_9_gain": _ratio((1 + alpha) / (1 + cost)),
    }


def _patterns(k: int, alpha: Fraction) -> dict[str, object]:
    law = [Fraction(0)] * (k + 1)
    for outcome in product((True, False), repeat=k):
        chance = Fraction(1)
        for kept in outcome:
            chance *= alpha if kept else 1 - alpha
        leading = outcome.index(False) if False in outcome else k
        law[leading] += chance
    geometric = [alpha**j * (1 - alpha) for j in range(k)] + [alpha**k]
    mean = sum((Fraction(j + 1) * law[j] for j in range(k + 1)), Fraction(0))
    return {
        "alpha": _ratio(alpha),
        "draft_tokens": k,
        "patterns": 2**k,
        "tokens_law": [_ratio(value) for value in law],
        "expected_tokens": _ratio(mean),
        "matches_capped_geometric": law == geometric,
        "matches_equation_1": mean == _tokens(k, alpha),
    }


def _break_even(k: int, cost: Fraction, denominator: int) -> Fraction:
    for numerator in range(1, denominator + 1):
        alpha = Fraction(numerator, denominator)
        value = (Fraction(k + 1) if alpha == 1 else _tokens(k, alpha)) / (k * cost + 1)
        if value >= 1:
            return alpha
    raise SpecTheoryVerificationError("no alpha breaks even")


def _expected_acceptance(raw: Mapping) -> dict[str, object]:
    grid = raw["acceptance"]
    alphas = [Fraction(text) for text in grid["alphas"]]
    costs = [Fraction(text) for text in grid["draft_costs"]]
    lengths = grid["draft_tokens"]
    even = grid["break_even_draft_tokens"]
    denominator = grid["break_even_denominator"]
    return {
        "draft_tokens": list(lengths),
        "break_even_draft_tokens": list(even),
        "break_even_denominator": denominator,
        "tokens": [
            {
                "alpha": _ratio(alpha),
                "tokens_per_step": [_ratio(_tokens(k, alpha)) for k in lengths],
            }
            for alpha in alphas
        ],
        "gains": [
            {"alpha": _ratio(alpha), "cells": [_best(alpha, cost) for cost in costs]}
            for alpha in alphas
        ],
        "break_even": [
            {
                "draft_cost": _ratio(cost),
                "break_even_alpha": [
                    _ratio(_break_even(k, cost, denominator)) for k in even
                ],
            }
            for cost in costs
        ],
        "patterns": [_patterns(k, alpha) for alpha in alphas for k in lengths],
    }


# The printed paper tables.


def _printed(text: str) -> tuple[Fraction, Fraction]:
    places = len(text.split(".")[1])
    return Fraction(text), Fraction(1, 2 * 10**places)


def _expected_paper(raw: Mapping) -> dict[str, object]:
    tables = raw["paper_tables"]
    first = []
    for row in tables["table_1"]["rows"]:
        alpha, _ = _printed(row["alpha"])
        gamma = row["gamma"]
        operations = (1 - alpha) * (gamma + 1) / (1 - alpha ** (gamma + 1))
        speed = _tokens(gamma, alpha)
        shown_ops, ops_half = _printed(row["operations"])
        shown_speed, speed_half = _printed(row["speed"])
        first.append(
            {
                **row,
                "operations_model": _ratio(operations),
                "speed_model": _ratio(speed),
                "operations_within_rounding": abs(operations - shown_ops) <= ops_half,
                "speed_within_rounding": abs(speed - shown_speed) <= speed_half,
            }
        )
    fourth = []
    for row in tables["table_4"]["rows"]:
        alpha, alpha_half = _printed(row["alpha"])
        cost, cost_half = _printed(row["c"])
        shown, half = _printed(row["expected"])
        gamma = row["gamma"]
        point = _gain(gamma, alpha, cost)
        low = _gain(gamma, alpha - alpha_half, cost + cost_half)
        high = _gain(gamma, alpha + alpha_half, cost - cost_half)
        fourth.append(
            {
                **row,
                "expected_model": _ratio(point),
                "expected_within_rounding": abs(point - shown) <= half,
                "range_low": _ratio(low),
                "range_high": _ratio(high),
                "range_within_rounding": low <= shown + half and high >= shown - half,
            }
        )
    return {
        key: {
            "source": tables[key]["source"],
            "section": tables[key]["section"],
            "label": tables[key]["label"],
            "rows": rows,
        }
        for key, rows in (("table_1", first), ("table_4", fourth))
    }


# The seeded draws, from the documented stream alone.


def _stream(alpha_text: str, k: int, seed: int) -> Iterator[int]:
    counter = 0
    while True:
        text = f"{_LABEL}:cell:{alpha_text}:{k}:{seed}:{counter}"
        digest = sha256(text.encode("ascii")).digest()
        for offset in (0, 4, 8, 12, 16, 20, 24, 28):
            yield int.from_bytes(digest[offset : offset + 4], "big")
        counter += 1


def _below(stream: Iterator[int], size: int) -> int:
    top = (2**32 // size) * size
    word = next(stream)
    while word >= top:
        word = next(stream)
    return word % size


def _draw(stream: Iterator[int], table: list[int]) -> int:
    point = _below(stream, sum(table))
    total = 0
    for index, weight in enumerate(table):
        total += weight
        if point < total:
            return index
    raise SpecTheoryVerificationError("a draw fell outside its table")


def _expected_cell(raw_sim: Mapping, alpha_text: str, k: int) -> dict[str, object]:
    alpha = Fraction(alpha_text)
    target = [Fraction(text) for text in raw_sim["target"]]
    draft = list(target)
    draft[raw_sim["shift_from"]] -= 1 - alpha
    draft[raw_sim["shift_to"]] += 1 - alpha
    scale = lcm(*(value.denominator for value in target + draft))
    big_p = [int(value * scale) for value in target]
    big_q = [int(value * scale) for value in draft]
    rest = [max(0, a - b) for a, b in zip(big_p, big_q)]
    steps, seed = raw_sim["steps"], raw_sim["seed"]
    stream = _stream(alpha_text, k, seed)
    histogram = [0] * (k + 1)
    first = [0] * len(target)
    emitted = checked = kept_total = 0
    for _ in range(steps):
        out: list[int] = []
        kept = 0
        rejected = False
        while kept < k and not rejected:
            token = _draw(stream, big_q)
            checked += 1
            if _below(stream, big_q[token]) < min(big_p[token], big_q[token]):
                kept += 1
                out.append(token)
            else:
                rejected = True
                out.append(_draw(stream, rest))
        if not rejected:
            out.append(_draw(stream, big_p))
        kept_total += kept
        histogram[kept] += 1
        for token in out:
            if emitted < steps:
                first[token] += 1
            emitted += 1
    law = [alpha**j * (1 - alpha) for j in range(k)] + [alpha**k]
    mean_law = sum(Fraction(j + 1) * law[j] for j in range(k + 1))
    variance = sum(Fraction((j + 1) ** 2) * law[j] for j in range(k + 1)) - mean_law**2
    mean = Fraction(emitted, steps)
    mean_z = (mean - _tokens(k, alpha)) ** 2 * steps / variance
    share = Fraction(kept_total, checked)
    share_z = (share - alpha) ** 2 * checked / (alpha * (1 - alpha))
    limit = raw_sim["z_bound"] ** 2
    token_z = Fraction(0)
    exact = True
    for count, chance in zip(first, target):
        if chance == 0 or chance == 1:
            exact = exact and count == chance * steps
        else:
            token_z = max(
                token_z,
                (Fraction(count, steps) - chance) ** 2
                * steps
                / (chance * (1 - chance)),
            )
    return {
        "alpha": _ratio(alpha),
        "draft_tokens": k,
        "draft": [_ratio(value) for value in draft],
        "steps": steps,
        "tokens": emitted,
        "tokens_histogram": histogram,
        "mean_tokens": _ratio(mean),
        "expected_tokens": _ratio(_tokens(k, alpha)),
        "variance": _ratio(variance),
        "mean_z_squared": _ratio(mean_z),
        "mean_within_bound": mean_z <= limit,
        "checked_drafts": checked,
        "accepted_drafts": kept_total,
        "acceptance": _ratio(share),
        "acceptance_z_squared": _ratio(share_z),
        "acceptance_within_bound": share_z <= limit,
        "first_token_counts": first,
        "token_z_squared_max": _ratio(token_z),
        "tokens_within_bound": exact and token_z <= limit,
    }


def _expected_simulation(raw: Mapping) -> dict[str, object]:
    spec = raw["simulation"]
    return {
        "seed": spec["seed"],
        "steps": spec["steps"],
        "z_bound": spec["z_bound"],
        "target": [_ratio(Fraction(text)) for text in spec["target"]],
        "cells": [
            _expected_cell(spec, alpha, k)
            for alpha in raw["acceptance"]["alphas"]
            for k in spec["draft_tokens"]
        ],
    }


# The sampling proof, from the closed form of Appendix A.1.


def _expected_case(case: Mapping) -> dict[str, object]:
    p = [Fraction(text) for text in case["p"]]
    q = [Fraction(text) for text in case["q"]]
    keep = [None if b == 0 else min(Fraction(1), a / b) for a, b in zip(p, q)]
    kept = [Fraction(0) if g is None else b * g for b, g in zip(q, keep)]
    beta = sum(kept, Fraction(0))
    excess = [max(Fraction(0), a - b) for a, b in zip(p, q)]
    mass = sum(excess, Fraction(0))
    rest = None if mass == 0 else [value / mass for value in excess]
    law = [
        kept[y] + (0 if rest is None else (1 - beta) * rest[y]) for y in range(len(p))
    ]
    overlap = sum((min(a, b) for a, b in zip(p, q)), Fraction(0))
    distance = sum((abs(a - b) for a, b in zip(p, q)), Fraction(0)) / 2
    rejecting = [b > 0 and g is not None and g < 1 for b, g in zip(q, keep)]
    spread = 0 if rest is None else sum(1 for value in rest if value > 0)
    paths = sum(1 for value in kept if value > 0) + spread * sum(rejecting)
    rows = []
    for token in range(len(p)):
        rows.append(
            {
                "token": token,
                "target": _ratio(p[token]),
                "draft": _ratio(q[token]),
                "accept_probability": None
                if keep[token] is None
                else _ratio(keep[token]),
                "accepted_mass": _ratio(kept[token]),
                "rejected_mass": _ratio(q[token] - kept[token]),
                "residual": None if rest is None else _ratio(rest[token]),
                "output": _ratio(law[token]),
            }
        )
    return {
        "name": case["name"],
        "vocabulary": len(p),
        "paths": paths,
        "draws": rows,
        "acceptance": _ratio(beta),
        "overlap": _ratio(overlap),
        "lk_distance": _ratio(distance),
        "residual_mass": _ratio(mass),
        "residual_used": rest is not None,
        "draft_zero_where_target_positive": any(b == 0 and a > 0 for a, b in zip(p, q)),
        "target_zero_where_draft_positive": any(a == 0 and b > 0 for a, b in zip(p, q)),
        "output_equals_target": law == p,
        "acceptance_equals_overlap": beta == overlap,
        "overlap_equals_one_minus_distance": overlap == 1 - distance,
        "residual_mass_equals_one_minus_acceptance": mass == 1 - beta,
    }


# The cost model, from the raw values of the embedded configs.


def _step(shape: Mapping, ctx: int, seqs: int, rows: int, peak, bandwidth):
    flops = (
        2 * shape["n"] * rows
        + 4 * shape["layers"] * rows * shape["heads"] * shape["dim"] * ctx
    )
    moved = shape["n"] * shape["width"] + seqs * ctx * shape["kv"]
    compute = Fraction(flops) / peak
    memory = Fraction(moved) / bandwidth
    return compute, memory, max(compute, memory)


def _bound(compute: Fraction, memory: Fraction) -> str:
    return "compute" if compute >= memory else "memory"


def _choice(alpha, k, gain, verify, theorem, fits, verdict, decode) -> dict:
    return {
        "alpha": _ratio(alpha),
        "best_draft_tokens": k,
        "gain": _ratio(gain),
        "verify_ms": None if verify is None else _ms(verify[2]),
        "verify_bound": None if verify is None else _bound(verify[0], verify[1]),
        "verify_ratio": None if verify is None else _ratio(verify[2] / decode),
        "theorem_3_8_gain": None if theorem is None else _ratio(theorem),
        "speculation_fits": fits,
        "verdict": verdict,
    }


def _expected_cost(raw: Mapping, references: Mapping) -> dict[str, object]:
    spec = raw["cost"]
    plan = references["model_plan"]["content"]
    devices = references["devices"]["content"]
    width = plan["bytes_per_element"]
    target = {
        "n": plan["parameter_count"],
        "layers": plan["layers"],
        "heads": plan["query_heads"],
        "dim": plan["head_dim"],
        "width": width,
        "kv": 2 * plan["layers"] * plan["kv_heads"] * plan["head_dim"] * width,
    }
    small_raw = spec["draft"]
    small = {
        "n": small_raw["parameter_count"],
        "layers": small_raw["layers"],
        "heads": small_raw["query_heads"],
        "dim": small_raw["head_dim"],
        "width": width,
        "kv": 2
        * small_raw["layers"]
        * small_raw["kv_heads"]
        * small_raw["head_dim"]
        * width,
    }
    budget = (
        plan["total_device_bytes"] - plan["model_bytes"] - plan["runtime_reserve_bytes"]
    )
    room = budget - small["n"] * width
    both = target["kv"] + small["kv"]
    # A sequence never holds more tokens than the context of the plan.
    limit = plan["context_tokens"]
    planned = plan["speculative"]
    plan_k = planned["draft_tokens"]
    plan_alpha = Fraction(
        planned["acceptance_numerator"], planned["acceptance_denominator"]
    )
    alphas = [Fraction(text) for text in spec["alphas"]]
    path = spec["math_path"]
    rows, described = [], []
    for device in devices["devices"]:
        listed = device["paths"][path]["listed_tflops"]
        tflops = Fraction(listed["value"])
        if listed["with_sparsity"]:
            tflops /= devices["sparsity"]["factor"]
        gbps = Fraction(device["memory_bandwidth_gb_per_second"]["value"])
        peak, bandwidth = tflops * _TERA, gbps * _GIGA
        described.append(
            {
                "device": device["key"],
                "device_name": device["name"],
                "target": device["target"],
                "math_path": path,
                "peak_tflops": _ratio(tflops),
                "memory_gb_per_second": _ratio(gbps),
                "ridge_flops_per_byte": _ratio(tflops * 1000 / gbps),
            }
        )
        for ctx in spec["context_tokens"]:
            for size in spec["batch_sizes"]:
                decode = _step(target, ctx, size, size, peak, bandwidth)
                draft = _step(small, ctx, size, size, peak, bandwidth)
                cost = draft[2] / decode[2]
                baseline = (
                    ctx + 1 <= limit and size * (ctx + 1) * target["kv"] <= budget
                )
                choices = []
                for alpha in alphas:
                    if not baseline:
                        choices.append(
                            _choice(
                                alpha,
                                0,
                                1,
                                None,
                                None,
                                False,
                                "does-not-fit",
                                decode[2],
                            )
                        )
                        continue
                    best = None
                    best_gain = Fraction(1)
                    k = 0
                    while 1 / ((1 - alpha) * ((k + 1) * cost + 1)) > best_gain:
                        k += 1
                        if ctx + k + 1 > limit or size * (ctx + k + 1) * both > room:
                            break
                        verify = _step(
                            target, ctx, size, size * (k + 1), peak, bandwidth
                        )
                        gain = _tokens(k, alpha) / (k * cost + verify[2] / decode[2])
                        if gain > best_gain:
                            best_gain = gain
                            best = (k, gain, verify, _gain(k, alpha, cost))
                    if best is None:
                        fits = ctx + 2 <= limit and size * (ctx + 2) * both <= room
                        verdict = "decode" if fits else "does-not-fit"
                        choices.append(
                            _choice(alpha, 0, 1, None, None, fits, verdict, decode[2])
                        )
                    else:
                        k, gain, verify, theorem = best
                        choices.append(
                            _choice(
                                alpha,
                                k,
                                gain,
                                verify,
                                theorem,
                                True,
                                "speculate",
                                decode[2],
                            )
                        )
                verify = _step(target, ctx, size, size * (plan_k + 1), peak, bandwidth)
                gain = _tokens(plan_k, plan_alpha) / (
                    plan_k * cost + verify[2] / decode[2]
                )
                fits = (
                    ctx + plan_k + 1 <= limit
                    and size * (ctx + plan_k + 1) * both <= room
                )
                if not (baseline and fits):
                    verdict = "does-not-fit"
                else:
                    verdict = "speculate" if gain > 1 else "decode"
                rows.append(
                    {
                        "device": device["key"],
                        "context_tokens": ctx,
                        "batch_size": size,
                        "decode_ms": _ms(decode[2]),
                        "decode_bound": _bound(decode[0], decode[1]),
                        "draft_ms": _ms(draft[2]),
                        "draft_bound": _bound(draft[0], draft[1]),
                        "draft_cost_ratio": _ratio(cost),
                        "baseline_fits": baseline,
                        "choices": choices,
                        "plan_point": _choice(
                            plan_alpha,
                            plan_k,
                            gain,
                            verify,
                            _gain(plan_k, plan_alpha, cost),
                            fits,
                            verdict,
                            decode[2],
                        ),
                    }
                )
    summary = []
    for device in devices["devices"]:
        for ctx in spec["context_tokens"]:
            mine = [
                row
                for row in rows
                if row["device"] == device["key"] and row["context_tokens"] == ctx
            ]
            compute = [r["batch_size"] for r in mine if r["decode_bound"] == "compute"]
            unfit = [r["batch_size"] for r in mine if not r["baseline_fits"]]
            for index, alpha in enumerate(alphas):
                paying = [
                    r["batch_size"]
                    for r in mine
                    if r["choices"][index]["verdict"] == "speculate"
                ]
                stops = [
                    r["batch_size"]
                    for r in mine
                    if r["choices"][index]["verdict"] == "decode"
                ]
                summary.append(
                    {
                        "device": device["key"],
                        "context_tokens": ctx,
                        "alpha": _ratio(alpha),
                        "largest_paying_batch": max(paying) if paying else None,
                        "first_batch_where_it_stops": min(stops) if stops else None,
                        "first_compute_bound_decode_batch": min(compute)
                        if compute
                        else None,
                        "first_batch_that_does_not_fit": min(unfit) if unfit else None,
                    }
                )
    return {
        "model": True,
        "measured": False,
        "rule": COST_RULE,
        "omitted": list(COST_OMITTED),
        "inputs": {
            "model_plan": {
                "name": plan["name"],
                "parameter_count": plan["parameter_count"],
                "layers": plan["layers"],
                "query_heads": plan["query_heads"],
                "kv_heads": plan["kv_heads"],
                "head_dim": plan["head_dim"],
                "bytes_per_element": width,
                "context_tokens": limit,
                "weight_bytes": target["n"] * width,
                "kv_bytes_per_token": target["kv"],
                "kv_budget_bytes": budget,
                "speculative_draft_tokens": plan_k,
                "speculative_alpha": _ratio(plan_alpha),
            },
            "draft": {
                **small_raw,
                "bytes_per_element": width,
                "weight_bytes": small["n"] * width,
                "kv_bytes_per_token": small["kv"],
            },
            "devices": described,
        },
        "rows": rows,
        "summary": summary,
    }


def _expected_summary(acceptance, paper, simulation, sampling, cost) -> dict:
    cells = [cell for row in acceptance["gains"] for cell in row["cells"]]
    fourth = paper["table_4"]["rows"]
    verdicts: dict[str, dict[str, int]] = {}
    for row in cost["rows"]:
        for choice in row["choices"]:
            counts = verdicts.setdefault(
                choice["alpha"]["decimal"], {verdict: 0 for verdict in _VERDICTS}
            )
            counts[choice["verdict"]] += 1
    return {
        "gain_cells": len(cells),
        "gain_cells_where_speculation_pays": sum(
            1 for cell in cells if cell["best_draft_tokens"] > 0
        ),
        "largest_best_draft_tokens": max(cell["best_draft_tokens"] for cell in cells),
        "pattern_tables": len(acceptance["patterns"]),
        "patterns_enumerated": sum(
            2 ** item["draft_tokens"] for item in acceptance["patterns"]
        ),
        "table_1_rows": len(paper["table_1"]["rows"]),
        "table_4_rows": len(fourth),
        "table_4_rows_within_rounding_at_printed_inputs": sum(
            1 for row in fourth if row["expected_within_rounding"]
        ),
        "table_4_rows_within_rounding_range": sum(
            1 for row in fourth if row["range_within_rounding"]
        ),
        "simulation_cells": len(simulation["cells"]),
        "simulated_steps": sum(cell["steps"] for cell in simulation["cells"]),
        "sampling_cases": len(sampling),
        "sampling_paths": sum(proof["paths"] for proof in sampling),
        "cost_rows": len(cost["rows"]),
        "cost_verdicts": verdicts,
    }


def _check_passed(acceptance, paper, simulation, sampling) -> None:
    """A sealed report never holds a failed check, so one means tampering."""

    for item in acceptance["patterns"]:
        _require(
            item["matches_capped_geometric"] and item["matches_equation_1"],
            "a pattern table does not sum to Equation (1)",
        )
    for row in paper["table_1"]["rows"]:
        _require(
            row["operations_within_rounding"] and row["speed_within_rounding"],
            "a Table 1 row does not reproduce",
        )
    for row in paper["table_4"]["rows"]:
        _require(row["range_within_rounding"], "a Table 4 row is out of its range")
    for cell in simulation["cells"]:
        _require(
            cell["mean_within_bound"]
            and cell["acceptance_within_bound"]
            and cell["tokens_within_bound"],
            "a simulation cell is outside its bound",
        )
    for proof in sampling:
        _require(all(proof[key] for key in _PROOFS), "a sampling proof fails")


def _check_references(references: object, raw: Mapping) -> None:
    _require(
        isinstance(references, dict) and set(references) == set(_ROLES),
        "references fields do not match",
    )
    pinned = raw["cost"]["references"]
    for role in _ROLES:
        item = references[role]
        _require(
            isinstance(item, dict) and set(item) == {"file", "sha256", "content"},
            f"references.{role} fields do not match",
        )
        _require(
            item["file"] == pinned[role]["file"]
            and item["sha256"] == pinned[role]["sha256"],
            f"references.{role} is not the file and digest that the config pins",
        )
        _require(
            _digest(item["content"]) == item["sha256"],
            f"references.{role} content does not match its pinned digest",
        )


def _verify(
    report: Mapping[str, object],
    config: SpecTheoryConfig | None,
    references: Mapping | None,
) -> SpecTheoryConfig:
    _require(
        type(report["schema_version"]) is int
        and report["schema_version"] == SCHEMA_VERSION,
        "unsupported report schema_version",
    )
    _require(report["kind"] == REPORT_KIND, f"report kind is not {REPORT_KIND}")
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    _require(
        report[DIGEST_FIELD] == _digest(unsigned),
        "report digest does not match its content",
    )
    _compare(dict(EVIDENCE_BOUNDARY), report["evidence_boundary"], "evidence_boundary")
    try:
        embedded = parse_config(report["config"])
    except (SpecTheoryError, TypeError) as error:
        raise SpecTheoryVerificationError(
            f"embedded config is invalid: {error}"
        ) from error
    _compare(embedded.to_mapping(), report["config"], "config")
    if config is not None:
        if type(config) is not SpecTheoryConfig:
            raise TypeError("config must be SpecTheoryConfig")
        _require(config == embedded, "report was not built from this config")
    _require(
        report["config_sha256"] == _digest(report["config"]),
        "config_sha256 does not match the config",
    )
    raw = report["config"]
    _check_references(report["references"], raw)
    if references is not None:
        _compare(
            {role: dict(item) for role, item in references.items()},
            report["references"],
            "references",
        )
    _compare(rule_mapping(), report["rules"], "rules")
    acceptance = _expected_acceptance(raw)
    _compare(acceptance, report["acceptance"], "acceptance")
    paper = _expected_paper(raw)
    _compare(paper, report["paper"], "paper")
    simulation = _expected_simulation(raw)
    _compare(simulation, report["simulation"], "simulation")
    sampling = [_expected_case(case) for case in raw["sampling"]["cases"]]
    _compare({"cases": sampling}, report["sampling"], "sampling")
    try:
        cost = _expected_cost(raw, report["references"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise SpecTheoryVerificationError(
            f"the embedded references cannot feed the cost model: {error!r}"
        ) from error
    _compare(cost, report["cost"], "cost")
    _check_passed(acceptance, paper, simulation, sampling)
    _compare(
        _expected_summary(acceptance, paper, simulation, sampling, cost),
        report["summary"],
        "summary",
    )
    try:
        rebuilt = seal_report(build_report(embedded, report["references"]))
    except SpecTheoryError as error:
        # The checks above have none of the lab's loader or budget checks, so
        # a crafted report can match every section and still fail here. The
        # report was read, so this is a rejection, not an invalid input.
        raise SpecTheoryVerificationError(
            f"the embedded config and references do not rebuild the report: {error}"
        ) from error
    _require(
        canonical_json_bytes(rebuilt) == canonical_json_bytes(dict(report)),
        "report differs from a fresh build of its config",
    )
    return embedded


def verify_report(
    report: object,
    *,
    config: SpecTheoryConfig | None = None,
    references: Mapping | None = None,
) -> SpecTheoryConfig:
    """Return the report's config only if every field reproduces.

    With ``config`` and ``references`` from the files, the report must also
    come from that config and embed those exact referenced configs.
    """

    if not isinstance(report, Mapping) or set(report) != _REPORT_FIELDS:
        raise SpecTheoryVerificationError("report fields do not match the schema")
    try:
        return _verify(report, config, references)
    except KernelLaunchVerificationError as error:
        raise SpecTheoryVerificationError(str(error)) from error


def load_report(
    path: Path,
    *,
    config: SpecTheoryConfig | None = None,
    references: Mapping | None = None,
) -> dict[str, object]:
    """Load canonical report bytes and verify every field.

    A file that cannot be read raises ``SpecTheoryError``. A file that was
    read but is not a canonical, reproducible report raises
    ``SpecTheoryVerificationError``.
    """

    try:
        payload = read_bounded(path, limit=MAX_REPORT_BYTES, label="report")
    except KernelLaunchError as error:
        raise SpecTheoryError(str(error)) from error
    try:
        report = loads_strict(payload, label="report")
    except KernelLaunchError as error:
        raise SpecTheoryVerificationError(str(error)) from error
    _require(type(report) is dict, "report must be a JSON object")
    _require(
        payload == canonical_json_bytes(report) + b"\n",
        "report bytes are not canonical JSON",
    )
    verify_report(report, config=config, references=references)
    return report
