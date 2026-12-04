"""Strict loader of the declared inputs of the Day 84 FSDP sharding lab.

Every number in ``config/day-84-fsdp-model.json`` is a declared input: it
names its source, the section and the words that the source states. The
byte counts per parameter come from Section 3.1 of the ZeRO paper
(Rajbhandari et al., arXiv:1910.02054): 2 bytes of fp16 parameters, 2 bytes
of fp16 gradients and K = 12 bytes of fp32 optimizer states for
mixed-precision Adam. The padding constants come from the torch 2.15.0
source that the lab host has installed. No value is a measurement.

``load_config`` refuses a missing or unknown field at every level, a bool as
an integer, a citation of a source that the table does not name, and a
non-https URL. It also holds the declared facts to their shape:

- the four strategies are DDP and ZeRO stages 1 to 3, in that order, and
  each stage shards the families of the one before it and one more, as
  Section 5 of the paper states;
- the optimizer parts add up to K;
- every installed source is torch 2.15.0, and the alignment and padding
  constants are its values, because ``fsdp_shard`` copies that source and
  its label names that version;
- the toy model of the sharding check is a chain of linear and layer-norm
  layers whose widths agree, small enough that every element value
  ``(i + 1) / value_denominator`` is exact in float32.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .matmul_model_reference import MatmulModelError
from .matmul_model_roofline import parse_decimal

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
FAMILIES = ("parameters", "gradients", "optimizer_states")
STRATEGIES = ("ddp", "zero-1", "zero-2", "zero-3")
SHARDED = ((), ("optimizer_states",), ("gradients", "optimizer_states"), FAMILIES)
FSDP_STRATEGIES = ("NO_SHARD", None, "SHARD_GRAD_OP", "FULL_SHARD")
FIT_APPROACHES = ("DDP", "FSDP", "RPC")
LAYER_KINDS = ("linear", "layer_norm")
CASE_APIS = ("fsdp1", "fsdp2")
CASE_STRATEGIES = ("FULL_SHARD", "SHARD_GRAD_OP", "NO_SHARD")
WRAPS = ("root", "per_layer")
MAX_PARAMETERS = 10**13
MAX_WORLD_SIZE = 1 << 20
MAX_CHECK_WORLD_SIZE = 4
MAX_TOY_ELEMENTS = 4096
MAX_LAYER_WIDTH = 64
TORCH_VERSION = "2.15.0"
# The torch 2.15.0 constants that fsdp_shard copies; its label names that version.
TORCH_SHARDING_VALUES = (
    ("alignment_bytes", 16),
    ("alignment_padding_value", 42),
    ("shard_padding_value", 0),
    ("per_parameter_padding_value", 0),
)
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_LABEL = re.compile(r"[0-9]+(?:\.[0-9]+)?[MBT]")
_TOP_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "sources",
    "talks",
    "model_states",
    "strategies",
    "model_sizes",
    "world_sizes",
    "paper_reference",
    "communication",
    "sharding",
    "fit",
}
_CITATION_FIELDS = {"status", "source", "section", "states"}
_DECLARED_FIELDS = _CITATION_FIELDS | {"value"}


class FsdpLabError(ValueError):
    """Raised when a Day 84 input, model, check or report breaks its contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FsdpLabError(message)


def _text(value: object, name: str, limit: int = 600) -> str:
    _require(
        type(value) is str
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.isascii()
        and value.isprintable(),
        f"{name} must be printable ASCII text of at most {limit} characters",
    )
    return value


def _slug(value: object, name: str) -> str:
    _require(
        type(value) is str and _SLUG.fullmatch(value) is not None,
        f"{name} must be a lowercase slug",
    )
    return value


def _integer(value: object, name: str, low: int, high: int) -> int:
    _require(
        type(value) is int and low <= value <= high,
        f"{name} must be an integer in [{low}, {high}]",
    )
    return value


def _object(value: object, expected: set[str], label: str) -> Mapping:
    try:
        return _fields(value, expected, label)
    except KernelLaunchError as error:
        raise FsdpLabError(str(error)) from error


def _array(value: object, label: str, low: int, high: int) -> list:
    _require(
        type(value) is list and low <= len(value) <= high,
        f"{label} must be a JSON array of {low} to {high} items",
    )
    return value


def decimal_value(text: object, name: str) -> Fraction:
    """Parse a canonical positive decimal string, as the paper prints it."""

    try:
        return parse_decimal(text, name)
    except MatmulModelError as error:
        raise FsdpLabError(str(error)) from error


def _increasing(values: object, name: str, low: int, high: int) -> tuple[int, ...]:
    items = _array(values, name, 1, 16)
    _require(
        all(type(item) is int and low <= item <= high for item in items)
        and items == sorted(set(items)),
        f"{name} must be 1 to 16 increasing integers in [{low}, {high}]",
    )
    return tuple(items)


@dataclass(frozen=True)
class Installed:
    """One installed file that a declared input quotes, pinned by its digest."""

    package: str
    version: str
    path: str
    sha256: str

    def __post_init__(self) -> None:
        _require(self.package == "torch", "an installed source must be torch")
        _require(
            self.version == TORCH_VERSION,
            f"an installed source must be torch {TORCH_VERSION}, the version that "
            "fsdp_shard copies",
        )
        _text(self.path, "installed path", 160)
        _require(
            self.path.startswith("torch/")
            and self.path.endswith(".py")
            and ".." not in self.path.split("/"),
            "an installed path must name a .py file inside the torch package",
        )
        _require(
            type(self.sha256) is str and _HEX64.fullmatch(self.sha256) is not None,
            "an installed sha256 must be 64 lowercase hex digits",
        )

    def to_mapping(self) -> dict[str, str]:
        return {
            "package": self.package,
            "version": self.version,
            "path": self.path,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class Source:
    """A public page or an installed source file that inputs cite."""

    key: str
    title: str
    read_on: str
    url: str | None
    installed: Installed | None

    def __post_init__(self) -> None:
        _slug(self.key, "a source key")
        _text(self.title, f"{self.key} title", 200)
        _require(
            type(self.read_on) is str and _DATE.fullmatch(self.read_on) is not None,
            f"{self.key} read_on must be a YYYY-MM-DD date",
        )
        _require(
            (self.url is None) != (self.installed is None),
            f"{self.key} must give exactly one of url and installed",
        )
        if self.url is not None:
            _text(self.url, f"{self.key} url", 200)
            _require(self.url.startswith("https://"), f"{self.key} url must be https")
        else:
            _require(
                type(self.installed) is Installed,
                f"{self.key} installed must be Installed",
            )

    def to_mapping(self) -> dict[str, object]:
        mapping: dict[str, object] = {"title": self.title, "read_on": self.read_on}
        if self.url is not None:
            mapping["url"] = self.url
        else:
            mapping["installed"] = self.installed.to_mapping()
        return mapping


@dataclass(frozen=True)
class Citation:
    """The source, section and quoted words behind one declared input."""

    source: str
    section: str
    states: str

    def __post_init__(self) -> None:
        _slug(self.source, "a cited source")
        _text(self.section, "section", 80)
        _text(self.states, "states")

    def to_mapping(self) -> dict[str, str]:
        return {
            "status": "declared",
            "source": self.source,
            "section": self.section,
            "states": self.states,
        }


@dataclass(frozen=True)
class Declared:
    """One declared value with its citation."""

    value: object
    citation: Citation

    def to_mapping(self) -> dict[str, object]:
        return {"value": self.value, **self.citation.to_mapping()}


@dataclass(frozen=True)
class ModelStates:
    """The ZeRO paper's bytes per parameter for mixed-precision Adam."""

    parameters: Declared
    gradients: Declared
    optimizer_states: Declared
    optimizer_parts: tuple[tuple[str, int], ...]
    gigabyte_bytes: Declared
    scope: Declared

    def __post_init__(self) -> None:
        for name in FAMILIES:
            _integer(getattr(self, name).value, f"{name} bytes", 1, 64)
        _require(
            [name for name, _ in self.optimizer_parts]
            == ["fp32_parameters", "momentum", "variance"]
            and all(type(size) is int and size > 0 for _, size in self.optimizer_parts)
            and sum(size for _, size in self.optimizer_parts)
            == self.optimizer_states.value,
            "optimizer parts must be fp32_parameters, momentum and variance, "
            "and they must add up to K",
        )
        _integer(self.gigabyte_bytes.value, "gigabyte_bytes", 1, 10**12)
        _require(
            self.scope.value == "model_states_only",
            "the memory scope must be model_states_only",
        )

    def bytes_per_parameter(self, family: str) -> int:
        _require(family in FAMILIES, f"family must be one of {FAMILIES}")
        return int(getattr(self, family).value)

    @property
    def total_bytes_per_parameter(self) -> int:
        return sum(self.bytes_per_parameter(family) for family in FAMILIES)

    def to_mapping(self) -> dict[str, object]:
        optimizer = self.optimizer_states.to_mapping()
        return {
            "parameters": self.parameters.to_mapping(),
            "gradients": self.gradients.to_mapping(),
            "optimizer_states": {
                "value": optimizer["value"],
                "parts": dict(self.optimizer_parts),
                **{key: optimizer[key] for key in _CITATION_FIELDS},
            },
            "gigabyte_bytes": self.gigabyte_bytes.to_mapping(),
            "scope": self.scope.to_mapping(),
        }


@dataclass(frozen=True)
class Strategy:
    """One data-parallel strategy: what each rank shards and its torch names."""

    key: str
    zero_stage: int
    paper_name: str
    fsdp_strategy: str | None
    torch_api: str
    sharded: tuple[str, ...]
    citation: Citation

    def __post_init__(self) -> None:
        _require(self.key in STRATEGIES, f"strategy must be one of {STRATEGIES}")
        index = STRATEGIES.index(self.key)
        _require(
            type(self.zero_stage) is int and self.zero_stage == index,
            f"{self.key} must be ZeRO stage {index}",
        )
        _text(self.paper_name, f"{self.key} paper_name", 40)
        _text(self.torch_api, f"{self.key} torch_api", 120)
        _require(
            self.fsdp_strategy == FSDP_STRATEGIES[index],
            f"{self.key} must map to the FSDP strategy {FSDP_STRATEGIES[index]}",
        )
        _require(
            self.sharded == SHARDED[index],
            f"{self.key} must shard exactly {list(SHARDED[index])}, in that order",
        )

    @property
    def replicated(self) -> tuple[str, ...]:
        return tuple(family for family in FAMILIES if family not in self.sharded)

    def to_mapping(self) -> dict[str, object]:
        return {
            "key": self.key,
            "zero_stage": self.zero_stage,
            "paper_name": self.paper_name,
            "fsdp_strategy": self.fsdp_strategy,
            "torch_api": self.torch_api,
            "sharded": list(self.sharded),
            **self.citation.to_mapping(),
        }


@dataclass(frozen=True)
class ModelSize:
    """One nominal parameter count, with the label the curriculum uses."""

    label: str
    parameters: int

    def __post_init__(self) -> None:
        _require(
            type(self.label) is str and _LABEL.fullmatch(self.label) is not None,
            "a model label must look like 125M, 1.3B or 1T",
        )
        _integer(self.parameters, f"{self.label} parameters", 1, MAX_PARAMETERS)

    def to_mapping(self) -> dict[str, object]:
        return {"label": self.label, "parameters": self.parameters}


@dataclass(frozen=True)
class PaperValue:
    """One per-device model-state figure in GB that the paper prints."""

    strategy: str
    gigabytes: str
    section: str
    states: str

    def __post_init__(self) -> None:
        _require(self.strategy in STRATEGIES, f"strategy must be one of {STRATEGIES}")
        decimal_value(self.gigabytes, f"{self.strategy} gigabytes")
        _text(self.section, "section", 80)
        _text(self.states, "states")

    def to_mapping(self) -> dict[str, str]:
        return {
            "strategy": self.strategy,
            "gigabytes": self.gigabytes,
            "section": self.section,
            "states": self.states,
        }


@dataclass(frozen=True)
class TableRow:
    """One DP degree of Table 1: a GB text for each model and stage."""

    world_size: int
    gigabytes: tuple[tuple[str, ...], ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "world_size": self.world_size,
            "gigabytes": [list(row) for row in self.gigabytes],
        }


@dataclass(frozen=True)
class PaperReference:
    """Figure 1 and Table 1 of the paper, kept to test the memory model."""

    source: str
    figure_parameters: int
    figure_world_size: int
    figure_values: tuple[PaperValue, ...]
    table_section: str
    table_states: str
    table_models: tuple[ModelSize, ...]
    table_strategies: tuple[str, ...]
    table_rows: tuple[TableRow, ...]

    def __post_init__(self) -> None:
        _slug(self.source, "paper source")
        _integer(self.figure_parameters, "figure parameters", 1, MAX_PARAMETERS)
        _integer(self.figure_world_size, "figure world_size", 1, MAX_WORLD_SIZE)
        _require(
            tuple(value.strategy for value in self.figure_values) == STRATEGIES,
            f"figure values must name the strategies {STRATEGIES} in order",
        )
        _text(self.table_section, "table section", 80)
        _text(self.table_states, "table states")
        _require(
            1 <= len(self.table_models) <= 4
            and len({model.label for model in self.table_models})
            == len(self.table_models),
            "table models must be 1 to 4 distinct models",
        )
        _require(
            self.table_strategies == STRATEGIES[1:],
            f"table strategies must be {list(STRATEGIES[1:])}",
        )
        sizes = [row.world_size for row in self.table_rows]
        _require(
            1 <= len(sizes) <= 12
            and all(type(size) is int and 1 <= size <= MAX_WORLD_SIZE for size in sizes)
            and sizes == sorted(set(sizes)),
            "table rows must have increasing distinct world sizes",
        )
        for row in self.table_rows:
            _require(
                len(row.gigabytes) == len(self.table_models)
                and all(len(cells) == 3 for cells in row.gigabytes),
                "each table row needs three GB values for each model",
            )
            for cells in row.gigabytes:
                for cell in cells:
                    decimal_value(cell, "table gigabytes")

    def to_mapping(self) -> dict[str, object]:
        return {
            "source": self.source,
            "figure_1": {
                "parameters": self.figure_parameters,
                "world_size": self.figure_world_size,
                "values": [value.to_mapping() for value in self.figure_values],
            },
            "table_1": {
                "section": self.table_section,
                "states": self.table_states,
                "models": [model.to_mapping() for model in self.table_models],
                "strategies": list(self.table_strategies),
                "rows": [row.to_mapping() for row in self.table_rows],
            },
        }


@dataclass(frozen=True)
class Communication:
    """The element width of the collectives and the paper's volume factors."""

    element_bytes: Declared
    ring: Declared
    paper_factors: tuple[tuple[str, Declared], ...]

    def __post_init__(self) -> None:
        _integer(self.element_bytes.value, "communication element_bytes", 1, 8)
        _require(
            self.ring.value == "reduce_scatter_plus_all_gather",
            "the ring must be reduce_scatter_plus_all_gather",
        )
        _require(
            tuple(name for name, _ in self.paper_factors) == STRATEGIES,
            f"paper factors must name the strategies {STRATEGIES} in order",
        )
        for name, factor in self.paper_factors:
            _integer(factor.value, f"{name} paper factor", 1, 8)

    def paper_factor(self, strategy: str) -> int:
        _require(strategy in STRATEGIES, f"strategy must be one of {STRATEGIES}")
        return int(dict(self.paper_factors)[strategy].value)

    def to_mapping(self) -> dict[str, object]:
        return {
            "element_bytes": self.element_bytes.to_mapping(),
            "ring": self.ring.to_mapping(),
            "paper_factors": [
                {"strategy": name, **factor.to_mapping()}
                for name, factor in self.paper_factors
            ],
        }


@dataclass(frozen=True)
class Layer:
    """One layer of the toy model: a linear map or a layer norm."""

    kind: str
    in_features: int | None
    out_features: int | None
    bias: bool | None
    size: int | None

    def __post_init__(self) -> None:
        _require(self.kind in LAYER_KINDS, f"layer kind must be one of {LAYER_KINDS}")
        if self.kind == "linear":
            _integer(self.in_features, "in_features", 1, MAX_LAYER_WIDTH)
            _integer(self.out_features, "out_features", 1, MAX_LAYER_WIDTH)
            _require(type(self.bias) is bool, "a linear bias flag must be a bool")
            _require(self.size is None, "a linear layer has no size")
        else:
            _integer(self.size, "layer_norm size", 1, MAX_LAYER_WIDTH)
            _require(
                (self.in_features, self.out_features, self.bias) == (None, None, None),
                "a layer norm has only a size",
            )

    @property
    def input_width(self) -> int:
        return self.in_features if self.kind == "linear" else self.size

    @property
    def output_width(self) -> int:
        return self.out_features if self.kind == "linear" else self.size

    def parameter_shapes(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        """Return the torch registration order: weight, then bias."""

        if self.kind == "linear":
            weight = ("weight", (self.out_features, self.in_features))
            return (weight, ("bias", (self.out_features,))) if self.bias else (weight,)
        return (("weight", (self.size,)), ("bias", (self.size,)))

    def to_mapping(self) -> dict[str, object]:
        if self.kind == "linear":
            return {
                "kind": self.kind,
                "in_features": self.in_features,
                "out_features": self.out_features,
                "bias": self.bias,
            }
        return {"kind": self.kind, "size": self.size}


@dataclass(frozen=True)
class ShardCase:
    """One way to wrap the toy model: FSDP1 or FSDP2, strategy and units."""

    key: str
    api: str
    strategy: str
    wrap: str
    use_orig_params: bool | None

    def __post_init__(self) -> None:
        _slug(self.key, "a case key")
        _require(self.api in CASE_APIS, f"case api must be one of {CASE_APIS}")
        _require(
            self.strategy in CASE_STRATEGIES,
            f"case strategy must be one of {CASE_STRATEGIES}",
        )
        _require(self.wrap in WRAPS, f"case wrap must be one of {WRAPS}")
        if self.api == "fsdp1":
            _require(
                type(self.use_orig_params) is bool,
                "an FSDP1 case needs a bool use_orig_params",
            )
        else:
            _require(
                self.use_orig_params is None and self.strategy == "FULL_SHARD",
                "an FSDP2 case is FULL_SHARD and has no use_orig_params",
            )

    def to_mapping(self) -> dict[str, object]:
        return {
            "key": self.key,
            "api": self.api,
            "strategy": self.strategy,
            "wrap": self.wrap,
            "use_orig_params": self.use_orig_params,
        }


@dataclass(frozen=True)
class Sharding:
    """The toy model, the cases and the torch padding constants of the check."""

    element_bytes: int
    value_denominator: int
    alignment_bytes: Declared
    alignment_padding_value: Declared
    shard_padding_value: Declared
    per_parameter_padding_value: Declared
    layers: tuple[Layer, ...]
    input_rows: int
    cases: tuple[ShardCase, ...]
    world_sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        _require(
            type(self.element_bytes) is int and self.element_bytes == 4,
            "sharding element_bytes must be 4: the toy model is float32",
        )
        _integer(self.value_denominator, "value_denominator", 2, 1 << 16)
        _require(
            self.value_denominator & (self.value_denominator - 1) == 0,
            "value_denominator must be a power of two, so each value is exact",
        )
        for name, value in TORCH_SHARDING_VALUES:
            declared = getattr(self, name).value
            _require(
                type(declared) is int and declared == value,
                f"{name} must be {value}, the torch {TORCH_VERSION} value that "
                "fsdp_shard copies",
            )
        _require(1 <= len(self.layers) <= 8, "the toy model needs 1 to 8 layers")
        for before, after in zip(self.layers, self.layers[1:]):
            _require(
                before.output_width == after.input_width,
                "each layer must take the width that the layer before it gives",
            )
        _require(
            0 < self.element_count <= MAX_TOY_ELEMENTS,
            f"the toy model must hold 1 to {MAX_TOY_ELEMENTS} elements",
        )
        _integer(self.input_rows, "input_rows", 1, 8)
        keys = [case.key for case in self.cases]
        _require(
            1 <= len(keys) <= 8 and len(set(keys)) == len(keys),
            "cases must be 1 to 8 distinct keys",
        )
        _require(
            1 <= len(self.world_sizes) <= MAX_CHECK_WORLD_SIZE
            and all(
                type(size) is int and 1 <= size <= MAX_CHECK_WORLD_SIZE
                for size in self.world_sizes
            )
            and list(self.world_sizes) == sorted(set(self.world_sizes)),
            f"sharding world sizes must increase inside [1, {MAX_CHECK_WORLD_SIZE}]",
        )

    @property
    def alignment_numel(self) -> int:
        return self.alignment_bytes.value // self.element_bytes

    @property
    def element_count(self) -> int:
        return sum(
            _numel(shape)
            for layer in self.layers
            for _, shape in layer.parameter_shapes()
        )

    def case(self, key: str) -> ShardCase:
        for case in self.cases:
            if case.key == key:
                return case
        raise FsdpLabError(f"the config declares no case {key!r}")

    def to_mapping(self) -> dict[str, object]:
        return {
            "element_bytes": self.element_bytes,
            "value_denominator": self.value_denominator,
            "alignment_bytes": self.alignment_bytes.to_mapping(),
            "alignment_padding_value": self.alignment_padding_value.to_mapping(),
            "shard_padding_value": self.shard_padding_value.to_mapping(),
            "per_parameter_padding_value": (
                self.per_parameter_padding_value.to_mapping()
            ),
            "layers": [layer.to_mapping() for layer in self.layers],
            "input_rows": self.input_rows,
            "cases": [case.to_mapping() for case in self.cases],
            "world_sizes": list(self.world_sizes),
        }


def _numel(shape: tuple[int, ...]) -> int:
    count = 1
    for size in shape:
        count *= size
    return count


@dataclass(frozen=True)
class Fit:
    """The declared device memory and the rules of the where-each-fits table."""

    device_memory: Declared
    device_label: str
    rules: tuple[tuple[str, Citation], ...]
    notes: tuple[tuple[str, Citation], ...]

    def __post_init__(self) -> None:
        _integer(self.device_memory.value, "device memory bytes", 1, 10**15)
        _text(self.device_label, "device label", 40)
        _require(
            tuple(name for name, _ in self.rules) == FIT_APPROACHES,
            f"fit rules must name {FIT_APPROACHES} in order",
        )
        topics = [topic for topic, _ in self.notes]
        _require(
            1 <= len(topics) <= 12 and len(set(topics)) == len(topics),
            "fit notes must be 1 to 12 distinct topics",
        )
        for topic in topics:
            _require(
                re.fullmatch(r"[a-z][a-z0-9_]{0,40}", topic) is not None,
                "a note topic must be a lowercase identifier",
            )

    def rule(self, approach: str) -> Citation:
        _require(
            approach in FIT_APPROACHES, f"approach must be one of {FIT_APPROACHES}"
        )
        return dict(self.rules)[approach]

    def note(self, topic: str) -> Citation:
        notes = dict(self.notes)
        _require(topic in notes, f"the config declares no note {topic!r}")
        return notes[topic]

    def to_mapping(self) -> dict[str, object]:
        memory = self.device_memory.to_mapping()
        return {
            "device_memory": {
                "value": memory["value"],
                "label": self.device_label,
                **{key: memory[key] for key in _CITATION_FIELDS},
            },
            "rules": [
                {"approach": name, **citation.to_mapping()}
                for name, citation in self.rules
            ],
            "notes": [
                {"topic": topic, **citation.to_mapping()}
                for topic, citation in self.notes
            ],
        }


@dataclass(frozen=True)
class Talk:
    """One curriculum talk; the learner has not watched it yet."""

    key: str
    title: str
    status: str

    def __post_init__(self) -> None:
        _slug(self.key, "a talk key")
        _text(self.title, "talk title", 160)
        _require(self.status == "pending_learner", "a talk status is pending_learner")

    def to_mapping(self) -> dict[str, str]:
        return {"key": self.key, "title": self.title, "status": self.status}


@dataclass(frozen=True)
class FsdpConfig:
    """Every declared input of the Day 84 model, check and table."""

    name: str
    statement: str
    sources: tuple[Source, ...]
    talks: tuple[Talk, ...]
    model_states: ModelStates
    strategies: tuple[Strategy, ...]
    model_sizes: tuple[ModelSize, ...]
    world_sizes: tuple[int, ...]
    paper_reference: PaperReference
    communication: Communication
    sharding: Sharding
    fit: Fit

    def __post_init__(self) -> None:
        _slug(self.name, "config name")
        _text(self.statement, "statement")
        keys = [source.key for source in self.sources]
        _require(keys and len(set(keys)) == len(keys), "sources must not repeat")
        _require(
            1 <= len(self.talks) <= 4
            and len({talk.key for talk in self.talks}) == len(self.talks),
            "talks must be 1 to 4 distinct keys",
        )
        _require(
            tuple(strategy.key for strategy in self.strategies) == STRATEGIES,
            f"strategies must be {STRATEGIES} in order",
        )
        labels = [size.label for size in self.model_sizes]
        counts = [size.parameters for size in self.model_sizes]
        _require(
            1 <= len(labels) <= 8
            and len(set(labels)) == len(labels)
            and counts == sorted(set(counts)),
            "model sizes must be 1 to 8 distinct labels with increasing counts",
        )
        missing = sorted(set(self.cited_sources()) - set(keys))
        _require(not missing, f"inputs cite sources that the table lacks: {missing}")

    def cited_sources(self) -> list[str]:
        """Return the source key of every declared input, in config order."""

        states = self.model_states
        cited = [
            item.citation.source
            for item in (
                states.parameters,
                states.gradients,
                states.optimizer_states,
                states.gigabyte_bytes,
                states.scope,
            )
        ]
        cited += [strategy.citation.source for strategy in self.strategies]
        cited.append(self.paper_reference.source)
        communication = self.communication
        cited += [
            communication.element_bytes.citation.source,
            communication.ring.citation.source,
        ]
        cited += [factor.citation.source for _, factor in communication.paper_factors]
        sharding = self.sharding
        cited += [
            item.citation.source
            for item in (
                sharding.alignment_bytes,
                sharding.alignment_padding_value,
                sharding.shard_padding_value,
                sharding.per_parameter_padding_value,
            )
        ]
        cited.append(self.fit.device_memory.citation.source)
        cited += [citation.source for _, citation in self.fit.rules]
        cited += [citation.source for _, citation in self.fit.notes]
        return cited

    def strategy(self, key: str) -> Strategy:
        _require(key in STRATEGIES, f"strategy must be one of {STRATEGIES}")
        return self.strategies[STRATEGIES.index(key)]

    def source(self, key: str) -> Source:
        for source in self.sources:
            if source.key == key:
                return source
        raise FsdpLabError(f"the config declares no source {key!r}")

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "sources": {source.key: source.to_mapping() for source in self.sources},
            "talks": [talk.to_mapping() for talk in self.talks],
            "model_states": self.model_states.to_mapping(),
            "strategies": [strategy.to_mapping() for strategy in self.strategies],
            "model_sizes": [size.to_mapping() for size in self.model_sizes],
            "world_sizes": list(self.world_sizes),
            "paper_reference": self.paper_reference.to_mapping(),
            "communication": self.communication.to_mapping(),
            "sharding": self.sharding.to_mapping(),
            "fit": self.fit.to_mapping(),
        }


def _citation(value: object, label: str, extra: set[str] = frozenset()) -> Citation:
    item = _object(value, _CITATION_FIELDS | set(extra), label)
    _require(item["status"] == "declared", f"{label} status must be declared")
    return Citation(item["source"], item["section"], item["states"])


def _declared(value: object, label: str, extra: set[str] = frozenset()) -> Declared:
    item = _object(value, _DECLARED_FIELDS | set(extra), label)
    return Declared(
        item["value"],
        _citation({key: item[key] for key in _CITATION_FIELDS}, label),
    )


def _source(key: str, value: object) -> Source:
    _require(isinstance(value, Mapping), f"source {key} must be an object")
    if "installed" in value:
        item = _object(value, {"title", "installed", "read_on"}, f"source {key}")
        pinned = _object(
            item["installed"], {"package", "version", "path", "sha256"}, "installed"
        )
        return Source(key, item["title"], item["read_on"], None, Installed(**pinned))
    item = _object(value, {"title", "url", "read_on"}, f"source {key}")
    return Source(key, item["title"], item["read_on"], item["url"], None)


def _model_states(value: object) -> ModelStates:
    item = _object(
        value,
        {"parameters", "gradients", "optimizer_states", "gigabyte_bytes", "scope"},
        "model_states",
    )
    optimizer = _object(
        item["optimizer_states"], _DECLARED_FIELDS | {"parts"}, "optimizer_states"
    )
    parts = _object(
        optimizer["parts"], {"fp32_parameters", "momentum", "variance"}, "parts"
    )
    return ModelStates(
        parameters=_declared(item["parameters"], "parameters"),
        gradients=_declared(item["gradients"], "gradients"),
        optimizer_states=_declared(
            {key: optimizer[key] for key in _DECLARED_FIELDS}, "optimizer_states"
        ),
        optimizer_parts=tuple(
            (name, parts[name]) for name in ("fp32_parameters", "momentum", "variance")
        ),
        gigabyte_bytes=_declared(item["gigabyte_bytes"], "gigabyte_bytes"),
        scope=_declared(item["scope"], "scope"),
    )


def _strategy(value: object) -> Strategy:
    item = _object(
        value,
        _CITATION_FIELDS
        | {"key", "zero_stage", "paper_name", "fsdp_strategy", "torch_api", "sharded"},
        "strategy",
    )
    _require(type(item["sharded"]) is list, "sharded must be a JSON array")
    return Strategy(
        key=item["key"],
        zero_stage=item["zero_stage"],
        paper_name=item["paper_name"],
        fsdp_strategy=item["fsdp_strategy"],
        torch_api=item["torch_api"],
        sharded=tuple(item["sharded"]),
        citation=_citation(
            {key: item[key] for key in _CITATION_FIELDS}, f"{item['key']} strategy"
        ),
    )


def _model_size(value: object) -> ModelSize:
    item = _object(value, {"label", "parameters"}, "model size")
    return ModelSize(item["label"], item["parameters"])


def _paper_reference(value: object) -> PaperReference:
    item = _object(value, {"source", "figure_1", "table_1"}, "paper_reference")
    figure = _object(
        item["figure_1"], {"parameters", "world_size", "values"}, "figure_1"
    )
    table = _object(
        item["table_1"],
        {"section", "states", "models", "strategies", "rows"},
        "table_1",
    )
    values = []
    for entry in _array(figure["values"], "figure values", 1, 8):
        point = _object(
            entry, {"strategy", "gigabytes", "section", "states"}, "figure value"
        )
        values.append(PaperValue(**point))
    rows = []
    for entry in _array(table["rows"], "table rows", 1, 12):
        row = _object(entry, {"world_size", "gigabytes"}, "table row")
        cells = _array(row["gigabytes"], "table row gigabytes", 1, 4)
        _require(
            all(type(group) is list for group in cells),
            "table gigabytes must be arrays",
        )
        rows.append(TableRow(row["world_size"], tuple(tuple(group) for group in cells)))
    _require(type(table["strategies"]) is list, "table strategies must be an array")
    return PaperReference(
        source=item["source"],
        figure_parameters=figure["parameters"],
        figure_world_size=figure["world_size"],
        figure_values=tuple(values),
        table_section=table["section"],
        table_states=table["states"],
        table_models=tuple(
            _model_size(model) for model in _array(table["models"], "models", 1, 4)
        ),
        table_strategies=tuple(table["strategies"]),
        table_rows=tuple(rows),
    )


def _communication(value: object) -> Communication:
    item = _object(value, {"element_bytes", "ring", "paper_factors"}, "communication")
    factors = []
    for entry in _array(item["paper_factors"], "paper_factors", 1, 8):
        factor = _object(entry, _DECLARED_FIELDS | {"strategy"}, "paper factor")
        factors.append(
            (
                factor["strategy"],
                _declared(
                    {key: factor[key] for key in _DECLARED_FIELDS},
                    f"{factor['strategy']} paper factor",
                ),
            )
        )
    return Communication(
        element_bytes=_declared(item["element_bytes"], "element_bytes"),
        ring=_declared(item["ring"], "ring"),
        paper_factors=tuple(factors),
    )


def _layer(value: object) -> Layer:
    _require(isinstance(value, Mapping), "a layer must be an object")
    if value.get("kind") == "linear":
        item = _object(value, {"kind", "in_features", "out_features", "bias"}, "layer")
        return Layer(
            "linear", item["in_features"], item["out_features"], item["bias"], None
        )
    item = _object(value, {"kind", "size"}, "layer")
    return Layer(item["kind"], None, None, None, item["size"])


def _sharding(value: object) -> Sharding:
    item = _object(
        value,
        {
            "element_bytes",
            "value_denominator",
            "alignment_bytes",
            "alignment_padding_value",
            "shard_padding_value",
            "per_parameter_padding_value",
            "layers",
            "input_rows",
            "cases",
            "world_sizes",
        },
        "sharding",
    )
    cases = []
    for entry in _array(item["cases"], "cases", 1, 8):
        case = _object(
            entry, {"key", "api", "strategy", "wrap", "use_orig_params"}, "case"
        )
        cases.append(ShardCase(**case))
    _require(type(item["world_sizes"]) is list, "world_sizes must be an array")
    return Sharding(
        element_bytes=item["element_bytes"],
        value_denominator=item["value_denominator"],
        alignment_bytes=_declared(item["alignment_bytes"], "alignment_bytes"),
        alignment_padding_value=_declared(
            item["alignment_padding_value"], "alignment_padding_value"
        ),
        shard_padding_value=_declared(
            item["shard_padding_value"], "shard_padding_value"
        ),
        per_parameter_padding_value=_declared(
            item["per_parameter_padding_value"], "per_parameter_padding_value"
        ),
        layers=tuple(_layer(layer) for layer in _array(item["layers"], "layers", 1, 8)),
        input_rows=item["input_rows"],
        cases=tuple(cases),
        world_sizes=tuple(item["world_sizes"]),
    )


def _fit(value: object) -> Fit:
    item = _object(value, {"device_memory", "rules", "notes"}, "fit")
    memory = _object(item["device_memory"], _DECLARED_FIELDS | {"label"}, "memory")
    rules = []
    for entry in _array(item["rules"], "fit rules", 1, 8):
        rule = _object(entry, _CITATION_FIELDS | {"approach"}, "fit rule")
        rules.append(
            (
                rule["approach"],
                _citation(
                    {key: rule[key] for key in _CITATION_FIELDS},
                    f"{rule['approach']} rule",
                ),
            )
        )
    notes = []
    for entry in _array(item["notes"], "fit notes", 1, 12):
        note = _object(entry, _CITATION_FIELDS | {"topic"}, "fit note")
        notes.append(
            (
                note["topic"],
                _citation(
                    {key: note[key] for key in _CITATION_FIELDS},
                    f"{note['topic']} note",
                ),
            )
        )
    return Fit(
        device_memory=_declared(
            {key: memory[key] for key in _DECLARED_FIELDS}, "device_memory"
        ),
        device_label=memory["label"],
        rules=tuple(rules),
        notes=tuple(notes),
    )


def parse_config(value: object) -> FsdpConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _object(value, _TOP_FIELDS, "config")
    _require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    sources = config["sources"]
    _require(isinstance(sources, Mapping) and sources, "sources must be an object")
    talks = []
    for entry in _array(config["talks"], "talks", 1, 4):
        talks.append(Talk(**_object(entry, {"key", "title", "status"}, "talk")))
    return FsdpConfig(
        name=config["name"],
        statement=config["statement"],
        sources=tuple(_source(key, item) for key, item in sources.items()),
        talks=tuple(talks),
        model_states=_model_states(config["model_states"]),
        strategies=tuple(
            _strategy(item) for item in _array(config["strategies"], "strategies", 1, 8)
        ),
        model_sizes=tuple(
            _model_size(item)
            for item in _array(config["model_sizes"], "model_sizes", 1, 8)
        ),
        world_sizes=_increasing(
            config["world_sizes"], "world_sizes", 1, MAX_WORLD_SIZE
        ),
        paper_reference=_paper_reference(config["paper_reference"]),
        communication=_communication(config["communication"]),
        sharding=_sharding(config["sharding"]),
        fit=_fit(config["fit"]),
    )


def read_config(path: Path) -> tuple[bytes, FsdpConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise FsdpLabError(str(error)) from error
    try:
        return payload, parse_config(decoded)
    except TypeError as error:
        raise FsdpLabError(f"invalid config: {error}") from error


def load_config(path: Path) -> FsdpConfig:
    return read_config(path)[1]


def config_sha256(payload: bytes) -> str:
    if type(payload) is not bytes:
        raise TypeError("payload must be bytes")
    return sha256(payload).hexdigest()
