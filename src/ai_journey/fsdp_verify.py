"""Independent verification of sealed Day 84 reports, on the CPU.

The verifier checks the field set, the label and its evidence boundary and
the SHA-256 seal. Then it rebuilds every section with other code than the
lab's, from the raw config mapping:

* the config from the raw file bytes, and its digest;
* each memory row and the paper check with its own exact formulas and its
  own rounding test;
* the ring volume of each strategy from a collective table written here;
* every simulated rank record from an element-by-element array of the flat
  parameter, not from the arithmetic of ``fsdp_shard``;
* the fit decisions from the raw device memory and its own byte formula;
* with a check section, the comparison of every rank receipt with that
  array layout, and the summary counts. A layout field or the grad layout
  of a receipt matches only when its JSON types agree and each float has
  the same bits, because ``==`` says that True equals 1, that 2.0 equals 2
  and that -0.0 equals 0.0.

Only text constants come from the lab modules. The verifier imports no
torch. A report that passes shows that its numbers follow from the declared
inputs and its receipts. It does not show that torch wrote the receipts:
only the label, the runner and the host say that.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Mapping
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .fsdp_comm import DAY57_NOTE, DERIVATION, SCHEDULES
from .fsdp_comm import LABEL as COMM_LABEL
from .fsdp_comm import OMITTED as COMM_OMITTED
from .fsdp_config import FsdpLabError
from .fsdp_fit import _NOTES as FIT_NOTES
from .fsdp_fit import BOUNDARY as FIT_BOUNDARY
from .fsdp_fit import LABEL as FIT_LABEL
from .fsdp_memory import CHECK_RULE, OMITTED, RULE
from .fsdp_memory import LABEL as MEMORY_LABEL
from .fsdp_probe import RECEIPT_SCHEMA
from .fsdp_report import (
    BOUNDARIES,
    DIGEST_FIELD,
    INJECTED_RUNNER,
    LABELS,
    MODEL_LABEL,
    REPORT_KIND,
    SCHEMA_VERSION,
    TORCH_LABEL,
    TORCH_RUNNER,
)
from .fsdp_shard import FLAT_RULE, PER_PARAMETER_RULE
from .fsdp_shard import LABEL as SHARD_LABEL
from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_json_bytes, loads_strict, read_bounded

MAX_REPORT_BYTES = 4 * 1024 * 1024
MAX_CONFIG_BYTES = 64 * 1024
_FAMILIES = ("parameters", "gradients", "optimizer_states")
# Pinned here, apart from fsdp_comm: (phase, operation, tensor) of each step.
_COLLECTIVES = {
    "ddp": (
        ("backward", "reduce_scatter", "gradients"),
        ("backward", "all_gather", "gradients"),
    ),
    "zero-1": (
        ("after_backward", "reduce_scatter", "gradients"),
        ("after_optimizer_step", "all_gather", "parameters"),
    ),
    "zero-2": (
        ("backward", "reduce_scatter", "gradients"),
        ("after_optimizer_step", "all_gather", "parameters"),
    ),
    "zero-3": (
        ("before_forward", "all_gather", "parameters"),
        ("before_backward", "all_gather", "parameters"),
        ("backward", "reduce_scatter", "gradients"),
    ),
}
# Pinned here, apart from fsdp_config: the torch 2.15.0 constants of the
# sharding label exact_simulation_of_torch_2_15_sharding.
_TORCH_SHARDING = (
    ("alignment_bytes", 16),
    ("alignment_padding_value", 42),
    ("shard_padding_value", 0),
    ("per_parameter_padding_value", 0),
)
_REPORT_FIELDS = {
    "schema_version",
    "kind",
    "label",
    "evidence_boundary",
    "config",
    "config_sha256",
    "memory",
    "communication",
    "sharding",
    "fit",
    "torch_check",
    "pending_learner_work",
    "recorded_at",
    "host",
    "host_load",
    "summary",
    DIGEST_FIELD,
}
# Pinned here, apart from fsdp_probe: the loss tolerance of a comparison.
_LOSS_TOLERANCE = 1e-6
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_TWO_GPU_WORK = (
    "Ajay must still train a small model with DDP on 2 GPUs, measure its "
    "scaling efficiency and explain why it is not 2x."
)


class FsdpVerificationError(FsdpLabError):
    """Raised when a report does not reproduce from its declared inputs."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FsdpVerificationError(message)


def _fields(value: object, expected: set[str], label: str) -> Mapping:
    _require(isinstance(value, Mapping), f"{label} must be an object")
    _require(set(value) == expected, f"{label} fields do not match")
    return value


def _finite_number(value: object) -> bool:
    """Return whether a JSON number is a finite float value.

    A JSON integer has no size limit, and ``math.isfinite`` raises
    OverflowError for one that no float holds. Here that is a rejection, not
    a crash of the verifier.
    """

    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _compare(expected: object, actual: object, path: str) -> None:
    if isinstance(expected, dict):
        _require(
            isinstance(actual, dict) and set(actual) == set(expected),
            f"{path} fields do not match",
        )
        for key in sorted(expected):
            _compare(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        _require(
            isinstance(actual, list) and len(actual) == len(expected),
            f"{path} rows do not match",
        )
        for index, (left, right) in enumerate(zip(expected, actual)):
            _compare(left, right, f"{path}[{index}]")
    else:
        _require(
            type(actual) is type(expected) and actual == expected,
            f"{path} does not match independent recomputation",
        )


def _same(expected: object, actual: object) -> bool:
    """Return whether two JSON values agree in type and value, floats in bits."""

    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            _same(expected[key], actual[key]) for key in expected
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same(left, right) for left, right in zip(expected, actual)
        )
    if isinstance(expected, float):
        return struct.pack("<d", actual) == struct.pack("<d", expected)
    return actual == expected


def _decimal(value: Fraction, places: int = 6) -> str:
    """Write a fraction with ``places`` decimals, half to even, by integers."""

    sign = "-" if value < 0 else ""
    numerator, denominator = abs(value.numerator), value.denominator
    whole, rest = divmod(numerator * 10**places, denominator)
    if 2 * rest > denominator or (2 * rest == denominator and whole % 2):
        whole += 1
    integer, part = divmod(whole, 10**places)
    return f"{sign}{integer}.{part:0{places}d}"


def _ratio(value: Fraction) -> dict[str, object]:
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal": _decimal(value),
    }


def _ceil(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _bytes(raw: Mapping) -> dict[str, int]:
    return {family: raw["model_states"][family]["value"] for family in _FAMILIES}


def _sharded(raw: Mapping) -> dict[str, set[str]]:
    return {item["key"]: set(item["sharded"]) for item in raw["strategies"]}


def _row(raw: Mapping, strategy: str, psi: int, world: int) -> dict[str, object]:
    widths = _bytes(raw)
    sharded = _sharded(raw)[strategy]
    shard = _ceil(psi, world)
    family_bytes = {
        family: widths[family] * (shard if family in sharded else psi)
        for family in _FAMILIES
    }
    replicated = sum(widths[family] for family in _FAMILIES if family not in sharded)
    split = sum(widths[family] for family in _FAMILIES if family in sharded)
    return {
        "strategy": strategy,
        "parameters": psi,
        "world_size": world,
        "shard_elements": shard if sharded else psi,
        "padding_elements": world * shard - psi if sharded else 0,
        "family_bytes": family_bytes,
        "padded_bytes": sum(family_bytes.values()),
        "paper_bytes": _ratio(replicated * psi + Fraction(split * psi, world)),
    }


def _form(model: Fraction, printed: str) -> tuple[str, bool]:
    places = len(printed.split(".")[1]) if "." in printed else 0
    scale = 10**places
    value = Fraction(printed)
    within = abs(model - value) * scale < 1
    scaled = model * scale
    if model == value:
        return "exact", within
    if math.floor(scaled + Fraction(1, 2)) == value * scale:
        return "rounded", within
    if math.floor(scaled) == value * scale:
        return "truncated", within
    return "other", within


def _paper_item(raw: Mapping, strategy: str, psi: int, world: int, printed: str):
    row = _row(raw, strategy, psi, world)
    paper = Fraction(row["paper_bytes"]["numerator"], row["paper_bytes"]["denominator"])
    model = paper / raw["model_states"]["gigabyte_bytes"]["value"]
    form, within = _form(model, printed)
    return {
        "strategy": strategy,
        "parameters": psi,
        "world_size": world,
        "printed_gigabytes": printed,
        "model_gigabytes": _ratio(model),
        "printed_form": form,
        "within_one_unit": within,
    }


def expected_memory(raw: Mapping) -> dict[str, object]:
    """Rebuild the memory section from the raw config mapping."""

    keys = [item["key"] for item in raw["strategies"]]
    rows = [
        {"label": size["label"], **_row(raw, key, size["parameters"], world)}
        for size in raw["model_sizes"]
        for world in raw["world_sizes"]
        for key in keys
    ]
    reference = raw["paper_reference"]
    figure = reference["figure_1"]
    figure_items = [
        _paper_item(
            raw,
            item["strategy"],
            figure["parameters"],
            figure["world_size"],
            item["gigabytes"],
        )
        for item in figure["values"]
    ]
    table = reference["table_1"]
    table_items = []
    for row in table["rows"]:
        for model, cells in zip(table["models"], row["gigabytes"]):
            for strategy, printed in zip(table["strategies"], cells):
                table_items.append(
                    {
                        "label": model["label"],
                        **_paper_item(
                            raw,
                            strategy,
                            model["parameters"],
                            row["world_size"],
                            printed,
                        ),
                    }
                )
    checks = figure_items + table_items
    return {
        "label": MEMORY_LABEL,
        "rule": list(RULE),
        "omitted": list(OMITTED),
        "bytes_per_parameter": _bytes(raw),
        "rows": rows,
        "paper_check": {
            "rule": CHECK_RULE,
            "figure_1": figure_items,
            "table_1": table_items,
            "all_within_one_unit": all(item["within_one_unit"] for item in checks),
            "forms": {
                form: sum(item["printed_form"] == form for item in checks)
                for form in ("exact", "rounded", "truncated", "other")
            },
        },
    }


def expected_communication(raw: Mapping) -> dict[str, object]:
    """Rebuild the ring volume of every strategy, size and world size."""

    width = raw["communication"]["element_bytes"]["value"]
    paper = {
        item["strategy"]: item["value"]
        for item in raw["communication"]["paper_factors"]
    }
    keys = [item["key"] for item in raw["strategies"]]
    _require(keys == list(_COLLECTIVES), "the strategies are not the pinned four")
    strategies = []
    for key in keys:
        steps = _COLLECTIVES[key]
        reasons = [item.reason for item in SCHEDULES[key]]
        _require(len(reasons) == len(steps), f"{key} schedule length changed")
        count = len(steps)
        strategies.append(
            {
                "strategy": key,
                "collectives": [
                    {
                        "phase": phase,
                        "operation": operation,
                        "tensor": tensor,
                        "reason": reason,
                    }
                    for (phase, operation, tensor), reason in zip(steps, reasons)
                ],
                "factor": f"{count} (N - 1) / N",
                "limit": count,
                "paper_factor": paper[key],
                "matches_paper": count == paper[key],
                "ratio_to_ddp": _ratio(Fraction(count, len(_COLLECTIVES["ddp"]))),
            }
        )
    rows = []
    for size in raw["model_sizes"]:
        psi = size["parameters"]
        for world in raw["world_sizes"]:
            for key in keys:
                count = len(_COLLECTIVES[key])
                exact = Fraction(count * (world - 1) * psi, world)
                padded = count * (world - 1) * _ceil(psi, world)
                rows.append(
                    {
                        "label": size["label"],
                        "strategy": key,
                        "parameters": psi,
                        "world_size": world,
                        "collectives": count,
                        "factor": _ratio(exact / psi),
                        "exact_elements": _ratio(exact),
                        "padded_elements": padded,
                        "padded_bytes": padded * width,
                    }
                )
    return {
        "label": COMM_LABEL,
        "derivation": list(DERIVATION),
        "omitted": list(COMM_OMITTED),
        "day57_note": DAY57_NOTE,
        "element_bytes": width,
        "strategies": strategies,
        "all_match_paper": all(item["matches_paper"] for item in strategies),
        "rows": rows,
    }


def _shapes(layer: Mapping) -> list[tuple[str, list[int]]]:
    if layer["kind"] == "linear":
        shapes = [("weight", [layer["out_features"], layer["in_features"]])]
        if layer["bias"]:
            shapes.append(("bias", [layer["out_features"]]))
        return shapes
    return [("weight", [layer["size"]]), ("bias", [layer["size"]])]


def _units(sharding: Mapping, case: Mapping) -> list[tuple[str, list[dict]]]:
    """Return the units of a case: names, shapes and model offsets."""

    offset = 0
    layers = []
    for index, layer in enumerate(sharding["layers"]):
        params = []
        for name, shape in _shapes(layer):
            count = math.prod(shape)
            params.append(
                {"name": name, "shape": shape, "offset": offset, "numel": count}
            )
            offset += count
        layers.append((str(index), params))
    if case["wrap"] == "root":
        merged = [
            {**param, "name": f"{index}.{param['name']}"}
            for index, params in layers
            for param in params
        ]
        return [("", merged)]
    return [(name, params) for name, params in layers if params]


def _flat_record(sharding: Mapping, case: Mapping, unit, world: int, rank: int):
    name, params = unit
    denominator = sharding["value_denominator"]
    align = (
        sharding["alignment_bytes"]["value"] // sharding["element_bytes"]
        if case["use_orig_params"]
        else 0
    )
    pad_value = float(sharding["alignment_padding_value"]["value"])
    cells = []
    for index, param in enumerate(params):
        if align and len(cells) % align:
            cells += [("pad", None, None)] * (align - len(cells) % align)
        cells += [("param", index, j) for j in range(param["numel"])]
    if align and len(cells) % world:
        cells += [("pad", None, None)] * (world - len(cells) % world)
    unpadded = len(cells)
    sharded = case["strategy"] != "NO_SHARD"
    chunk = _ceil(unpadded, world) if sharded else unpadded
    first = rank * chunk if sharded else 0
    padded = cells + [("zero", None, None)] * (
        chunk * world - unpadded if sharded else 0
    )
    window = padded[first : first + chunk]
    runs: list[list[object]] = []
    for kind, index, _ in cells:
        key = (kind, index)
        if runs and runs[-1][0] == key:
            runs[-1][1] += 1
        else:
            runs.append([key, 1])
    values = []
    for kind, index, j in window:
        if kind == "param":
            values.append(float(Fraction(params[index]["offset"] + j + 1, denominator)))
        elif kind == "pad":
            values.append(pad_value)
        else:
            values.append(float(sharding["shard_padding_value"]["value"]))
    infos = []
    for index in range(len(params)):
        where = [
            (position, j)
            for position, (kind, owner, j) in enumerate(window)
            if kind == "param" and owner == index
        ]
        if not where:
            infos.append([False, None, None, None, None])
        else:
            infos.append([True, where[0][0], len(where), where[0][1], where[-1][1]])
    return {
        "unit": name,
        "kind": "flat_parameter",
        "fqns": [param["name"] for param in params],
        "numels_with_padding": [count for _, count in runs],
        "is_padding_mask": [key[0] == "pad" for key, _ in runs],
        "unpadded_numel": unpadded,
        "sharded_numel": chunk,
        "shard_numel_padded": sum(kind == "zero" for kind, _, _ in window),
        "infos": infos,
        "values": values,
    }


def _per_parameter_record(sharding: Mapping, unit, world: int, rank: int):
    name, params = unit
    denominator = sharding["value_denominator"]
    pad_value = float(sharding["per_parameter_padding_value"]["value"])
    records = []
    for param in params:
        rows = list(range(param["shape"][0]))
        row_numel = param["numel"] // len(rows)
        size = _ceil(len(rows), world)
        mine = rows[rank * size : (rank + 1) * size]
        values = [
            float(Fraction(param["offset"] + row * row_numel + column + 1, denominator))
            for row in mine
            for column in range(row_numel)
        ]
        values += [pad_value] * ((size - len(mine)) * row_numel)
        records.append(
            {
                "shape": list(param["shape"]),
                "sharded_shape": [len(mine), *param["shape"][1:]],
                "padded_shape": [size, *param["shape"][1:]],
                "values": values,
            }
        )
    return {"unit": name, "kind": "per_parameter", "parameters": records}


def rank_record(sharding: Mapping, case: Mapping, world: int, rank: int) -> dict:
    """Rebuild one rank's record of one case from element arrays."""

    units = _units(sharding, case)
    if case["api"] == "fsdp2":
        records = [_per_parameter_record(sharding, unit, world, rank) for unit in units]
    else:
        records = [_flat_record(sharding, case, unit, world, rank) for unit in units]
    return {"case": case["key"], "units": records}


def _stored(record: Mapping) -> tuple[int, int]:
    if record["kind"] == "flat_parameter":
        owned = sum(info[2] for info in record["infos"] if info[0])
        return len(record["values"]), owned
    held = sum(len(item["values"]) for item in record["parameters"])
    owned = sum(math.prod(item["sharded_shape"]) for item in record["parameters"])
    return held, owned


def expected_sharding(raw: Mapping) -> dict[str, object]:
    """Rebuild the simulated layout of every case and world size."""

    sharding = raw["sharding"]
    for name, value in _TORCH_SHARDING:
        declared = sharding[name]["value"]
        _require(
            type(declared) is int and declared == value,
            f"sharding {name} is not {value}, the torch 2.15.0 value that the "
            "sharding label names",
        )
    cases = []
    for case in sharding["cases"]:
        for world in sharding["world_sizes"]:
            records = [
                rank_record(sharding, case, world, rank) for rank in range(world)
            ]
            units = []
            for index, (name, params) in enumerate(_units(sharding, case)):
                stored = [_stored(record["units"][index]) for record in records]
                elements = sum(param["numel"] for param in params)
                units.append(
                    {
                        "unit": name,
                        "parameters": [param["name"] for param in params],
                        "elements": elements,
                        "held_per_rank": [held for held, _ in stored],
                        "parameter_elements_per_rank": [owned for _, owned in stored],
                        "copies": sum(owned for _, owned in stored) // elements,
                        "padding": sum(held - owned for held, owned in stored),
                    }
                )
            cases.append(
                {
                    "case": case["key"],
                    "api": case["api"],
                    "strategy": case["strategy"],
                    "wrap": case["wrap"],
                    "use_orig_params": case["use_orig_params"],
                    "world_size": world,
                    "units": units,
                    "elements": sum(unit["elements"] for unit in units),
                    "padding": sum(unit["padding"] for unit in units),
                }
            )
    total = sum(
        math.prod(shape) for layer in sharding["layers"] for _, shape in _shapes(layer)
    )
    return {
        "label": SHARD_LABEL,
        "flat_rule": list(FLAT_RULE),
        "per_parameter_rule": list(PER_PARAMETER_RULE),
        "elements": total,
        "cases": cases,
    }


def expected_fit(raw: Mapping) -> dict[str, object]:
    """Rebuild the fit table and each size decision with its own byte formula."""

    fit = raw["fit"]
    capacity = fit["device_memory"]["value"]
    citation = ("status", "source", "section", "states")
    rows = [
        {
            "approach": rule["approach"],
            **FIT_NOTES[rule["approach"]],
            "rule": {key: rule[key] for key in citation},
        }
        for rule in fit["rules"]
    ]
    total = sum(_bytes(raw).values())
    decisions = []
    for size in raw["model_sizes"]:
        psi = size["parameters"]
        smallest = {}
        for key in ("zero-1", "zero-2", "zero-3"):
            smallest[key] = next(
                (
                    world
                    for world in raw["world_sizes"]
                    if _row(raw, key, psi, world)["padded_bytes"] <= capacity
                ),
                None,
            )
        replica = total * psi
        if replica <= capacity:
            decision = "DDP"
        elif smallest["zero-3"] is not None:
            decision = "FSDP"
        else:
            decision = "none"
        decisions.append(
            {
                "label": size["label"],
                "parameters": psi,
                "replica_bytes": replica,
                "device_memory_bytes": capacity,
                "replica_fits": replica <= capacity,
                "smallest_world_size": smallest,
                "decision": decision,
                "rpc_selected": False,
            }
        )
    return {
        "label": FIT_LABEL,
        "boundary": FIT_BOUNDARY,
        "device": {"label": fit["device_memory"]["label"], "bytes": capacity},
        "rows": rows,
        "decisions": decisions,
        "notes": [
            {"topic": note["topic"], **{key: note[key] for key in citation}}
            for note in fit["notes"]
        ],
    }


def _grad_layout(record: Mapping) -> list[object]:
    return [
        unit["sharded_numel"]
        if unit["kind"] == "flat_parameter"
        else [item["sharded_shape"] for item in unit["parameters"]]
        for unit in record["units"]
    ]


def _check_receipt(receipt: object, rank: int, world: int, cases: list) -> Mapping:
    item = _fields(
        receipt,
        {"schema", "rank", "world_size", "backend", "device", "torch_version", "cases"},
        "receipt",
    )
    _require(item["schema"] == RECEIPT_SCHEMA, "receipt schema is not the probe's")
    _require(
        type(item["rank"]) is int and item["rank"] == rank,
        "receipts must be in rank order",
    )
    _require(
        type(item["world_size"]) is int and item["world_size"] == world,
        "a receipt names another world size",
    )
    _require(
        item["backend"] == "gloo" and item["device"] == "cpu",
        "receipts must come from CPU and gloo",
    )
    _require(
        isinstance(item["cases"], list) and len(item["cases"]) == len(cases),
        "a receipt must hold every declared case",
    )
    for observed, case in zip(item["cases"], cases):
        _fields(
            observed,
            {"case", "units", "loss", "local_loss", "grad_layout"},
            "receipt case",
        )
        _require(observed["case"] == case["key"], "receipt cases are out of order")
        for name in ("loss", "local_loss"):
            _require(
                _finite_number(observed[name]),
                "a receipt loss must be a finite number",
            )
    return item


def _losses_agree(loss: object, local: object) -> bool:
    """Compare two finite losses with the tolerance pinned here."""

    if not (_finite_number(loss) and _finite_number(local)):
        return False
    return math.isclose(loss, local, rel_tol=_LOSS_TOLERANCE, abs_tol=_LOSS_TOLERANCE)


def _comparison(sharding: Mapping, case: Mapping, world: int, rank: int, observed):
    expected = rank_record(sharding, case, world, rank)
    units = observed["units"]
    if (
        not isinstance(units, list)
        or len(units) != len(expected["units"])
        or not all(isinstance(unit, Mapping) for unit in units)
    ):
        fields = ["units"]
    else:
        fields = sorted(
            {
                key
                for left, right in zip(expected["units"], units)
                for key in set(left) | set(right)
                if not _same(left.get(key), right.get(key))
            }
        )
    return {
        "world_size": world,
        "rank": rank,
        "case": case["key"],
        "layout_matches": not fields,
        "mismatched_fields": fields,
        "loss_matches_local": _losses_agree(observed["loss"], observed["local_loss"]),
        "grad_layout_matches": _same(_grad_layout(expected), observed["grad_layout"]),
    }


def _verify_check(section: object, raw: Mapping, label: str) -> None:
    if label == MODEL_LABEL:
        _require(section is None, "a declared model report holds no check section")
        return
    check = _fields(
        section,
        {
            "runner",
            "backend",
            "device",
            "torch_version",
            "world_sizes",
            "runs",
            "comparisons",
            "summary",
        },
        "torch_check",
    )
    runner = TORCH_RUNNER if label == TORCH_LABEL else INJECTED_RUNNER
    _require(check["runner"] == runner, "the runner does not fit the label")
    _require(
        check["backend"] == "gloo" and check["device"] == "cpu",
        "the check must stay CPU and gloo evidence",
    )
    sharding = raw["sharding"]
    _require(
        _same(sharding["world_sizes"], check["world_sizes"]),
        "the check must cover every declared world size",
    )
    runs = check["runs"]
    _require(
        isinstance(runs, list) and len(runs) == len(sharding["world_sizes"]),
        "the check needs one run for each world size",
    )
    comparisons = []
    for run, world in zip(runs, sharding["world_sizes"]):
        _fields(run, {"world_size", "receipts"}, "run")
        _require(
            type(run["world_size"]) is int and run["world_size"] == world,
            "runs are out of order",
        )
        receipts = run["receipts"]
        _require(
            isinstance(receipts, list) and len(receipts) == world,
            "a run needs one receipt for each rank",
        )
        for rank, receipt in enumerate(receipts):
            item = _check_receipt(receipt, rank, world, sharding["cases"])
            _require(
                item["torch_version"] == check["torch_version"]
                and isinstance(item["torch_version"], str),
                "receipts name different torch versions",
            )
            for observed, case in zip(item["cases"], sharding["cases"]):
                comparisons.append(_comparison(sharding, case, world, rank, observed))
    _compare(comparisons, check["comparisons"], "torch_check.comparisons")
    counts = {
        name: sum(bool(row[name]) for row in comparisons)
        for name in ("layout_matches", "loss_matches_local", "grad_layout_matches")
    }
    _compare(
        {
            "comparisons": len(comparisons),
            **counts,
            "all_match": all(value == len(comparisons) for value in counts.values()),
        },
        check["summary"],
        "torch_check.summary",
    )


def _expected_summary(report: Mapping) -> dict[str, object]:
    paper = report["memory"]["paper_check"]
    check = report["torch_check"]
    return {
        "config_sha256": report["config_sha256"],
        "paper_check_within_one_unit": paper["all_within_one_unit"],
        "paper_check_forms": paper["forms"],
        "communication_matches_paper": report["communication"]["all_match_paper"],
        "decisions": {
            row["label"]: row["decision"] for row in report["fit"]["decisions"]
        },
        "sharding_padding": {
            f"{item['case']}@{item['world_size']}": item["padding"]
            for item in report["sharding"]["cases"]
        },
        "torch_check": None if check is None else check["summary"],
    }


def _check_host(report: Mapping) -> None:
    _require(
        type(report["recorded_at"]) is str
        and _STAMP.fullmatch(report["recorded_at"]) is not None,
        "recorded_at must be a UTC time stamp",
    )
    host = _fields(report["host"], {"python", "machine", "system"}, "host")
    _require(all(type(value) is str and value for value in host.values()), "host text")
    load = _fields(report["host_load"], {"before", "after"}, "host_load")
    for values in load.values():
        _require(
            isinstance(values, list)
            and len(values) == 3
            and all(_finite_number(value) and value >= 0 for value in values),
            "a load average must be three finite nonnegative numbers",
        )


def verify_report(report: object, config: Path) -> Mapping:
    """Verify the seal and rebuild every section from the raw config file."""

    report = _fields(report, _REPORT_FIELDS, "report")
    _require(
        type(report["schema_version"]) is int
        and report["schema_version"] == SCHEMA_VERSION,
        "unsupported report schema",
    )
    _require(report["kind"] == REPORT_KIND, "unexpected report kind")
    label = report["label"]
    _require(label in LABELS, "unknown report label")
    _compare(dict(BOUNDARIES[label]), report["evidence_boundary"], "evidence_boundary")
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    try:
        digest = sha256(canonical_json_bytes(unsigned)).hexdigest()
    except KernelLaunchError as error:
        raise FsdpVerificationError("report is not canonical JSON") from error
    _require(report[DIGEST_FIELD] == digest, "report seal does not match its fields")
    if not isinstance(config, Path):
        raise TypeError("config must be pathlib.Path")
    try:
        payload = read_bounded(config, limit=MAX_CONFIG_BYTES, label="config")
        raw = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise FsdpLabError(str(error)) from error
    _require(
        report["config_sha256"] == sha256(payload).hexdigest(),
        "the report was built from another config",
    )
    _compare(raw, report["config"], "config")
    _compare(expected_memory(raw), report["memory"], "memory")
    _compare(expected_communication(raw), report["communication"], "communication")
    _compare(expected_sharding(raw), report["sharding"], "sharding")
    _compare(expected_fit(raw), report["fit"], "fit")
    _verify_check(report["torch_check"], raw, label)
    pending = [
        f"Ajay must still watch the talk {talk['title']}." for talk in raw["talks"]
    ]
    _compare(pending + [_TWO_GPU_WORK], report["pending_learner_work"], "pending")
    _check_host(report)
    _compare(_expected_summary(report), report["summary"], "summary")
    return report


def load_report(path: Path, config: Path) -> Mapping:
    """Read one bounded, strict JSON report and verify it against the config.

    A file that cannot be read as strict JSON raises ``FsdpLabError``, an
    invalid input; a report that reads but does not reproduce raises
    ``FsdpVerificationError``.
    """

    if not isinstance(path, Path):
        raise TypeError("report path must be pathlib.Path")
    try:
        payload = read_bounded(path, limit=MAX_REPORT_BYTES, label="report")
        report = loads_strict(payload, label="report")
    except KernelLaunchError as error:
        raise FsdpLabError(str(error)) from error
    return verify_report(report, config)
