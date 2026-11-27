"""Independent verification of sealed Day 83 collective reports, on the CPU.

The verifier trusts no number in a report. It checks the field set, the fixed
evidence boundary and the SHA-256 seal, parses the embedded config, and can
bind the report to a config file. Then it recomputes each section with its own
code instead of the simulator's:

* NCCL's tree from the parent rule (r ^ b) | 2b alone, with the children found
  by inverting the parents, the depths by walking up, and the second tree by
  the mirror or the shift;
* every ring, tree and double tree schedule from closed forms and those
  parents, run in pure Python on exact integers, with the contribution counts
  of each element packed eight bits per source rank into one integer;
* every input from the declared NumPy stream, and every digest with
  ``struct`` and ``hashlib``;
* the closed forms, the crossovers and the prediction table in fractions,
  from the raw config values, with its own decimal rounding.

The first field that differs is named. Last, the report must equal, byte for
byte, a fresh build of the lab code from its config.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy

from .collective_config import CollectiveModelConfig, parse_config
from .collective_report import (
    DIGEST_FIELD,
    EVIDENCE_BOUNDARY,
    REPORT_KIND,
    SCHEMA_VERSION,
    build_report,
    rule_mapping,
    seal_report,
)
from .collective_schedule import CollectiveError
from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import canonical_json_bytes, loads_strict, read_bounded
from .kernel_launch_verify import KernelLaunchVerificationError, _compare

MAX_REPORT_BYTES = 4 * 1024 * 1024
# Pinned here independently of the modules that the build uses.
_SEED = 83
_RANKS = tuple(range(2, 17))
_ELEMENTS = (1, 3, 7, 16, 31, 64, 97)
_ALGORITHMS = ("ring", "tree", "double_tree")
_TREES = ("tree", "double_tree")
_EXAMPLE = (4, 10)
_METRIC_MULTIPLE = 12
_BOUND = 1 << 20
_PLACES = 6
_REPORT_FIELDS = {
    "schema_version",
    "kind",
    "config",
    "config_sha256",
    "rules",
    "simulation",
    "examples",
    "trees",
    "cost",
    "metrics",
    "prediction",
    "summary",
    "evidence_boundary",
    DIGEST_FIELD,
}


class CollectiveVerificationError(CollectiveError):
    """Raised when a report does not reproduce from its declared config."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CollectiveVerificationError(message)


def _canonical_digest(value: object) -> str:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()


def _ceil(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


def _decimal(value: Fraction) -> str:
    scaled = round(value * 10**_PLACES)
    whole, part = divmod(abs(scaled), 10**_PLACES)
    return f"{'-' if scaled < 0 else ''}{whole}.{part:0{_PLACES}d}"


def _ratio(value: Fraction) -> dict[str, object]:
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal": _decimal(value),
    }


# NCCL's trees, from the parent rule only.


def _parents(ranks: int) -> list[int]:
    parents = [-1]
    for rank in range(1, ranks):
        bit = rank & -rank
        up = (rank ^ bit) | (bit << 1)
        parents.append(up if up < ranks else rank ^ bit)
    return parents


def _children(parents: list[int]) -> list[list[int]]:
    children: list[list[int]] = [[] for _ in parents]
    for rank, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(rank)
    return children


def _second(parents: list[int]) -> list[int]:
    ranks = len(parents)

    def rank_at(position: int) -> int:
        return (position + 1) % ranks if ranks % 2 else ranks - 1 - position

    second = [0] * ranks
    for position, parent in enumerate(parents):
        second[rank_at(position)] = -1 if parent == -1 else rank_at(parent)
    return second


def _second_children(parents: list[int]) -> list[list[int]]:
    ranks = len(parents)

    def rank_at(position: int) -> int:
        return (position + 1) % ranks if ranks % 2 else ranks - 1 - position

    children = _children(parents)
    result: list[list[int]] = [[] for _ in parents]
    for position, kids in enumerate(children):
        result[rank_at(position)] = [rank_at(child) for child in kids]
    return result


def _depths(parents: list[int]) -> list[int]:
    depths = []
    for rank in range(len(parents)):
        depth, current = 0, rank
        while parents[current] != -1:
            current = parents[current]
            depth += 1
        depths.append(depth)
    return depths


def _tree(parents: list[int], children: list[list[int]]) -> dict[str, object]:
    depths = _depths(parents)
    depth = max(depths)
    return {
        "parents": parents,
        "children": children,
        "depth": depth,
        "interior": [rank for rank, kids in enumerate(children) if kids],
        "level_fanout": [
            max(len(children[r]) for r in range(len(parents)) if depths[r] == level)
            for level in range(depth)
        ],
    }


def _trees(ranks: int) -> list[tuple[list[int], list[list[int]]]]:
    first = _parents(ranks)
    return [(first, _children(first)), (_second(first), _second_children(first))]


@lru_cache(maxsize=None)
def _fanout(ranks: int) -> int:
    return sum(_tree(*_trees(ranks)[0])["level_fanout"])


# Schedules from closed forms, run in pure Python.


def _chunks(elements: int, parts: int) -> list[tuple[int, int]]:
    base, extra = divmod(elements, parts)
    chunks, start = [], 0
    for index in range(parts):
        stop = start + base + (index < extra)
        chunks.append((start, stop))
        start = stop
    return chunks


def _schedule(algorithm: str, ranks: int, elements: int) -> tuple[list, list]:
    if algorithm == "ring":
        chunks = _chunks(elements, ranks)
        steps = [
            (
                "reduce_scatter",
                [(r, (r + 1) % ranks, (r - s) % ranks, "reduce") for r in range(ranks)],
            )
            for s in range(ranks - 1)
        ] + [
            (
                "all_gather",
                [
                    (r, (r + 1) % ranks, (r + 1 - s) % ranks, "copy")
                    for r in range(ranks)
                ],
            )
            for s in range(ranks - 1)
        ]
        return chunks, steps
    trees = _trees(ranks)[: 1 if algorithm == "tree" else 2]
    chunks = _chunks(elements, len(trees))
    shapes = [(parents, kids, _depths(parents)) for parents, kids in trees]
    height = max(max(depths) for _, _, depths in shapes)
    steps = []
    for step in range(1, height + 1):
        transfers = []
        for chunk, (parents, _, depths) in enumerate(shapes):
            level = max(depths) - step + 1
            transfers += [
                (r, parents[r], chunk, "reduce")
                for r in range(ranks)
                if level >= 1 and depths[r] == level
            ]
        steps.append(("reduce", transfers))
    for step in range(1, height + 1):
        transfers = []
        for chunk, (_, kids, depths) in enumerate(shapes):
            for r in range(ranks):
                if step <= max(depths) and depths[r] == step - 1:
                    transfers += [(r, child, chunk, "copy") for child in kids[r]]
        steps.append(("broadcast", transfers))
    return chunks, steps


def _loads(ranks, chunks, steps, element_bytes) -> list[dict[str, object]]:
    loads = []
    for _, transfers in steps:
        sent, received, links = [0] * ranks, [0] * ranks, {}
        for source, destination, chunk, _ in transfers:
            size = (chunks[chunk][1] - chunks[chunk][0]) * element_bytes
            sent[source] += size
            received[destination] += size
            links[(source, destination)] = links.get((source, destination), 0) + size
        loads.append({"sent": sent, "received": received, "links": links})
    return loads


def _counts(ranks, chunks, steps, element_bytes) -> dict[str, int]:
    loads = _loads(ranks, chunks, steps, element_bytes)
    sent = [sum(load["sent"][r] for load in loads) for r in range(ranks)]
    received = [sum(load["received"][r] for load in loads) for r in range(ranks)]
    links: dict[tuple[int, int], int] = {}
    for load in loads:
        for key, size in load["links"].items():
            links[key] = links.get(key, 0) + size
    return {
        "steps": len(steps),
        "critical_bytes": sum(
            max(max(load["sent"]), max(load["received"])) for load in loads
        ),
        "total_bytes": sum(sent),
        "max_rank_sent_bytes": max(sent),
        "max_rank_received_bytes": max(received),
        "max_link_bytes": max(links.values()),
        "links": len(links),
    }


def _pack(values: list[int]) -> bytes:
    return struct.pack(f"<{len(values)}q", *values)


def _check(ranks: int, elements: int, chunks, steps) -> dict[str, object]:
    stream = numpy.random.default_rng([_SEED, ranks, elements])
    drawn = stream.integers(-_BOUND, _BOUND, size=(ranks, elements), dtype=numpy.int64)
    inputs = [[int(value) for value in row] for row in drawn]
    values = [row[:] for row in inputs]
    packed = [[1 << (8 * rank)] * elements for rank in range(ranks)]
    for _, transfers in steps:
        held_values = [row[:] for row in values]
        held_packed = [row[:] for row in packed]
        for source, destination, chunk, operation in transfers:
            start, stop = chunks[chunk]
            for index in range(start, stop):
                if operation == "reduce":
                    values[destination][index] += held_values[source][index]
                    packed[destination][index] += held_packed[source][index]
                else:
                    values[destination][index] = held_values[source][index]
                    packed[destination][index] = held_packed[source][index]
    total = [sum(row[index] for row in inputs) for index in range(elements)]
    every = sum(1 << (8 * rank) for rank in range(ranks))
    return {
        "input_sha256": sha256(_pack([v for row in inputs for v in row])).hexdigest(),
        "sum_sha256": sha256(_pack(total)).hexdigest(),
        "ranks_matching_sum": sum(row == total for row in values),
        "contributions_exact": all(cell == every for row in packed for cell in row),
    }


def _formula(algorithm: str, ranks: int, elements: int, width: int) -> dict:
    levels = (ranks - 1).bit_length()
    if algorithm == "ring":
        return {
            "steps": 2 * (ranks - 1),
            "critical_bytes": 2 * (ranks - 1) * _ceil(elements, ranks) * width,
        }
    halves = elements if algorithm == "tree" else _ceil(elements, 2)
    return {"steps": 2 * levels, "critical_bytes": 2 * _fanout(ranks) * halves * width}


def _expected_simulation(width: int) -> dict[str, object]:
    cases = []
    for algorithm in _ALGORITHMS:
        for ranks in _RANKS:
            for elements in _ELEMENTS:
                chunks, steps = _schedule(algorithm, ranks, elements)
                cases.append(
                    {
                        "algorithm": algorithm,
                        "ranks": ranks,
                        "elements": elements,
                        "counts": _counts(ranks, chunks, steps, width),
                        "formula": _formula(algorithm, ranks, elements, width),
                        "check": _check(ranks, elements, chunks, steps),
                    }
                )
    return {
        "seed": _SEED,
        "element_bytes": width,
        "ranks": list(_RANKS),
        "elements": list(_ELEMENTS),
        "cases": cases,
    }


def _expected_example(algorithm: str, width: int) -> dict[str, object]:
    ranks, elements = _EXAMPLE
    chunks, steps = _schedule(algorithm, ranks, elements)
    loads = _loads(ranks, chunks, steps, width)
    trees = {"ring": [], "tree": _trees(ranks)[:1], "double_tree": _trees(ranks)}
    return {
        "algorithm": algorithm,
        "ranks": ranks,
        "elements": elements,
        "element_bytes": width,
        "chunks": [
            {"index": index, "start": start, "stop": stop}
            for index, (start, stop) in enumerate(chunks)
        ],
        "trees": [_tree(parents, kids) for parents, kids in trees[algorithm]],
        "steps": [
            {
                "step": index,
                "phase": phase,
                "transfers": [
                    {
                        "source": source,
                        "destination": destination,
                        "chunk": chunk,
                        "start": chunks[chunk][0],
                        "stop": chunks[chunk][1],
                        "bytes": (chunks[chunk][1] - chunks[chunk][0]) * width,
                        "operation": operation,
                    }
                    for source, destination, chunk, operation in transfers
                ],
                "sent_bytes": load["sent"],
                "received_bytes": load["received"],
                "critical_bytes": max(max(load["sent"]), max(load["received"])),
                "links": [
                    {"source": s, "destination": d, "bytes": size}
                    for (s, d), size in sorted(load["links"].items())
                ],
            }
            for index, ((phase, transfers), load) in enumerate(
                zip(steps, loads), start=1
            )
        ],
        "counts": _counts(ranks, chunks, steps, width),
    }


def _expected_trees() -> list[dict[str, object]]:
    rows = []
    for ranks in _RANKS:
        (first, first_kids), (second, second_kids) = _trees(ranks)
        nodes = [
            {r for r, kids in enumerate(k) if kids} for k in (first_kids, second_kids)
        ]
        both = sorted(nodes[0] & nodes[1])
        rows.append(
            {
                "ranks": ranks,
                "first": _tree(first, first_kids),
                "second": _tree(second, second_kids),
                "roles": {
                    "ranks": ranks,
                    "first_nodes": sorted(nodes[0]),
                    "second_nodes": sorted(nodes[1]),
                    "nodes_in_both": both,
                    "leaves_in_both": sorted(set(range(ranks)) - nodes[0] - nodes[1]),
                    "blog_statement_holds": not both,
                },
                "fanout_sum": _fanout(ranks),
            }
        )
    return rows


def _steps(algorithm: str, ranks: int) -> int:
    return 2 * (ranks - 1) if algorithm == "ring" else 2 * (ranks - 1).bit_length()


def _coefficient(algorithm: str, ranks: int) -> Fraction:
    if algorithm == "ring":
        return Fraction(2 * (ranks - 1), ranks)
    return Fraction(_fanout(ranks) * (2 if algorithm == "tree" else 1))


def _crossing(ranks: int, alpha: Fraction, beta: Fraction, tree: str) -> dict:
    saved = _steps("ring", ranks) - _steps(tree, ranks)
    extra = _coefficient(tree, ranks) - _coefficient("ring", ranks)
    if saved == 0 and extra == 0:
        kind, size = "equal", None
    elif saved <= 0:
        kind, size = "ring_never_slower", None
    else:
        kind, size = "crossover", _ratio(saved * alpha / (extra * beta))
    return {"ranks": ranks, "tree_algorithm": tree, "kind": kind, "message_bytes": size}


def _model(raw: Mapping, system: Mapping, nodes: int) -> tuple[Fraction, Fraction]:
    def number(item: Mapping) -> Fraction:
        return Fraction(str(item["value"]))

    nvlink = (
        number(system["nvlink_links_per_gpu"])
        * number(system["nvlink_link_gb_per_second_each_direction"])
        * 10**9
    )
    if nodes == 1:
        micro, rate = number(raw["latency"]["nvlink_step_microseconds"]), nvlink
    else:
        network = (
            number(system["ports_per_node"])
            * number(system["port_gbit_per_second"])
            * 10**9
            / 8
        )
        micro = number(raw["latency"]["network_step_microseconds"])
        rate = min(nvlink, network)
    return micro / 10**6, 1 / rate


def _expected_cost(raw: Mapping) -> dict[str, object]:
    rows = [
        {
            "ranks": ranks,
            "algorithm": algorithm,
            "latency_steps": _steps(algorithm, ranks),
            "bandwidth_coefficient": _ratio(_coefficient(algorithm, ranks)),
        }
        for ranks in _RANKS
        for algorithm in _ALGORITHMS
    ]
    sweeps = []
    for system in raw["systems"]:
        alpha, beta = _model(raw, system, 1)
        sweeps.append(
            {
                "system": system["key"],
                "alpha_seconds": _ratio(alpha),
                "beta_seconds_per_byte": _ratio(beta),
                "crossovers": [
                    _crossing(ranks, alpha, beta, tree)
                    for ranks in _RANKS
                    for tree in _TREES
                ],
            }
        )
    return {"rows": rows, "nvlink_sweeps": sweeps}


def _expected_metrics(width: int) -> list[dict[str, object]]:
    rows = []
    for ranks in _RANKS:
        elements = _METRIC_MULTIPLE * ranks
        chunks, steps = _schedule("ring", ranks, elements)
        sent = _counts(ranks, chunks, steps, width)["max_rank_sent_bytes"]
        rows.append(
            {
                "ranks": ranks,
                "elements": elements,
                "busbw_factor": _ratio(Fraction(2 * (ranks - 1), ranks)),
                "ring_send_factor": _ratio(Fraction(sent, elements * width)),
            }
        )
    return rows


def _expected_prediction(raw: Mapping) -> dict[str, object]:
    width = raw["element_bytes"]
    rows = []
    for system in raw["systems"]:
        gpus = system["gpus_per_node"]["value"]
        for nodes in raw["node_counts"]:
            ranks = nodes * gpus
            alpha, beta = _model(raw, system, nodes)
            messages = []
            for size in raw["message_bytes"]:
                elements = size // width
                entries = []
                for algorithm in _ALGORITHMS:
                    formula = _formula(algorithm, ranks, elements, width)
                    seconds = (
                        formula["steps"] * alpha + formula["critical_bytes"] * beta
                    )
                    rate = Fraction(size) / seconds
                    entries.append(
                        {
                            "algorithm": algorithm,
                            "steps": formula["steps"],
                            "critical_bytes": formula["critical_bytes"],
                            "time_microseconds": _ratio(seconds * 10**6),
                            "algbw_gb_per_second": _ratio(rate / 10**9),
                            "busbw_gb_per_second": _ratio(
                                rate * Fraction(2 * (ranks - 1), ranks) / 10**9
                            ),
                            "_seconds": seconds,
                        }
                    )
                best = min(entries, key=lambda item: item["_seconds"])["algorithm"]
                for entry in entries:
                    del entry["_seconds"]
                messages.append(
                    {"message_bytes": size, "fastest": best, "algorithms": entries}
                )
            rows.append(
                {
                    "system": system["key"],
                    "nodes": nodes,
                    "ranks": ranks,
                    "link": "nvlink" if nodes == 1 else "network",
                    "alpha_seconds": _ratio(alpha),
                    "beta_seconds_per_byte": _ratio(beta),
                    "crossovers": [_crossing(ranks, alpha, beta, t) for t in _TREES],
                    "messages": messages,
                }
            )
    return {"model": True, "measured": False, "placements": rows}


def _expected_summary(simulation, trees, prediction) -> dict[str, object]:
    cases = simulation["cases"]
    smallest = [row["messages"][0]["fastest"] for row in prediction["placements"]]
    largest = [row["messages"][-1]["fastest"] for row in prediction["placements"]]
    return {
        "simulated_cases": len(cases),
        "cases_matching_numpy_sum": sum(
            c["check"]["ranks_matching_sum"] == c["ranks"]
            and c["check"]["contributions_exact"]
            for c in cases
        ),
        "cases_matching_formula": sum(
            c["formula"]
            == {
                "steps": c["counts"]["steps"],
                "critical_bytes": c["counts"]["critical_bytes"],
            }
            for c in cases
        ),
        "ranks_where_no_rank_is_a_node_in_both_trees": [
            row["ranks"] for row in trees if not row["roles"]["nodes_in_both"]
        ],
        "ranks_where_a_rank_is_a_node_in_both_trees": [
            row["ranks"] for row in trees if row["roles"]["nodes_in_both"]
        ],
        "placements": len(prediction["placements"]),
        "predictions": len(prediction["placements"])
        * len(prediction["placements"][0]["messages"])
        * len(_ALGORITHMS),
        "fastest_at_smallest_message": {a: smallest.count(a) for a in _ALGORITHMS},
        "fastest_at_largest_message": {a: largest.count(a) for a in _ALGORITHMS},
    }


def _verify(
    report: Mapping[str, object], config: CollectiveModelConfig | None
) -> CollectiveModelConfig:
    _require(
        type(report["schema_version"]) is int
        and report["schema_version"] == SCHEMA_VERSION,
        "unsupported report schema_version",
    )
    _require(report["kind"] == REPORT_KIND, f"report kind is not {REPORT_KIND}")
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    _require(
        report[DIGEST_FIELD] == _canonical_digest(unsigned),
        "report digest does not match its content",
    )
    _compare(dict(EVIDENCE_BOUNDARY), report["evidence_boundary"], "evidence_boundary")
    try:
        embedded = parse_config(report["config"])
    except (CollectiveError, TypeError) as error:
        raise CollectiveVerificationError(
            f"embedded config is invalid: {error}"
        ) from error
    _compare(embedded.to_mapping(), report["config"], "config")
    if config is not None:
        if type(config) is not CollectiveModelConfig:
            raise TypeError("config must be CollectiveModelConfig")
        _require(config == embedded, "report was not built from this config")
    _require(
        report["config_sha256"] == _canonical_digest(report["config"]),
        "config_sha256 does not match the config",
    )
    _compare(rule_mapping(), report["rules"], "rules")
    raw = report["config"]
    width = raw["element_bytes"]
    simulation = _expected_simulation(width)
    _compare(simulation, report["simulation"], "simulation")
    _compare(
        [_expected_example(algorithm, width) for algorithm in _ALGORITHMS],
        report["examples"],
        "examples",
    )
    trees = _expected_trees()
    _compare(trees, report["trees"], "trees")
    _compare(_expected_cost(raw), report["cost"], "cost")
    _compare(_expected_metrics(width), report["metrics"], "metrics")
    prediction = _expected_prediction(raw)
    _compare(prediction, report["prediction"], "prediction")
    _compare(
        _expected_summary(simulation, trees, prediction), report["summary"], "summary"
    )
    rebuilt = seal_report(build_report(embedded))
    _require(
        canonical_json_bytes(rebuilt) == canonical_json_bytes(dict(report)),
        "report differs from a fresh build of its config",
    )
    return embedded


def verify_report(
    report: object, *, config: CollectiveModelConfig | None = None
) -> CollectiveModelConfig:
    """Return the report's config only if every field reproduces."""

    if not isinstance(report, Mapping) or set(report) != _REPORT_FIELDS:
        raise CollectiveVerificationError("report fields do not match the schema")
    try:
        return _verify(report, config)
    except KernelLaunchVerificationError as error:
        raise CollectiveVerificationError(str(error)) from error


def load_report(
    path: Path, *, config: CollectiveModelConfig | None = None
) -> dict[str, object]:
    """Load canonical report bytes and verify every field.

    A file that cannot be read raises ``CollectiveError``. A file that was
    read but is not a canonical, reproducible report raises
    ``CollectiveVerificationError``.
    """

    try:
        payload = read_bounded(path, limit=MAX_REPORT_BYTES, label="report")
    except KernelLaunchError as error:
        raise CollectiveError(str(error)) from error
    try:
        report = loads_strict(payload, label="report")
    except KernelLaunchError as error:
        raise CollectiveVerificationError(str(error)) from error
    _require(type(report) is dict, "report must be a JSON object")
    _require(
        payload == canonical_json_bytes(report) + b"\n",
        "report bytes are not canonical JSON",
    )
    verify_report(report, config=config)
    return report
