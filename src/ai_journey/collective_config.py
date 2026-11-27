"""Strict loader of the declared inputs of the Day 83 topology model.

Every number in ``config/day-83-collective-model.json`` is a declared input.
It names its source page, the words that the page states, and the status
``declared``. No number is a measurement, and nothing on this host ran over
NVLink, NVSwitch or InfiniBand.

``load_config`` refuses a missing or unknown field at every level, a bool as
an integer, a decimal that is not canonical, a URL that is not https, a
source that the table lacks and a source that no input cites. Three checks
tie the inputs together:

* links x the rate of one link in each direction x 2 must equal the NVLink
  rate of one GPU: 12 x 25 x 2 = 600 GB/s for A100, 18 x 25 x 2 = 900 GB/s
  for H100, as the Ampere and Hopper blogs state;
* the NVSwitch GPU-to-GPU rate must equal that NVLink rate, so one GPU can
  use all its links to any other GPU of the node;
* the InfiniBand name fixes the 4x port rate: HDR 200 Gb/s, NDR 400 Gb/s.

The model reads two derived rates. A GPU sends on NVLink at links x the rate
of one link in one direction: 300 GB/s for A100, 450 GB/s for H100. A node
sends on the network at ports x port rate / 8 bits: 8 x 25 = 200 GB/s for
HDR and 8 x 50 = 400 GB/s for NDR. GB/s and Gb/s count 10**9 bytes and bits.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .collective_schedule import CollectiveError, require_int
from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .matmul_model_reference import MatmulModelError
from .matmul_model_roofline import parse_decimal

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 64 * 1024
STATUS = "declared"
GPUS_PER_NODE = 8
INFINIBAND_RATES = {"HDR": Fraction(200), "NDR": Fraction(400)}
NVLINK_GENERATIONS = (3, 4)
MAX_NODES = 64
MAX_MESSAGE_BYTES = 1 << 30
GIGA = 10**9
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "element_bytes",
    "node_counts",
    "message_bytes",
    "sources",
    "latency",
    "systems",
}
_SOURCE_FIELDS = {"title", "url", "read_on"}
_DECLARED_FIELDS = {"value", "status", "source", "states"}
_LATENCY_FIELDS = {"nvlink_step_microseconds", "network_step_microseconds"}
_COUNT_LIMITS = {
    "gpus_per_node": 1024,
    "nvlink_links_per_gpu": 64,
    "ports_per_node": 64,
}
_COUNT_INPUTS = tuple(_COUNT_LIMITS)
_RATE_INPUTS = (
    "nvlink_link_gb_per_second_each_direction",
    "nvlink_gpu_gb_per_second",
    "nvswitch_gpu_to_gpu_gb_per_second",
    "port_gbit_per_second",
)
_SYSTEM_FIELDS = {
    "key",
    "name",
    "nvlink_generation",
    "infiniband_rate",
    *_COUNT_INPUTS,
    *_RATE_INPUTS,
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CollectiveError(message)


def _text(value: object, name: str, limit: int = 400) -> str:
    _require(
        type(value) is str
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.isascii()
        and value.isprintable(),
        f"{name} must be printable ASCII text of at most {limit} characters",
    )
    return value


def _object(value: object, expected: set[str], label: str) -> Mapping:
    try:
        return _fields(value, expected, label)
    except KernelLaunchError as error:
        raise CollectiveError(str(error)) from error


def _decimal(value: object, name: str) -> Fraction:
    try:
        return parse_decimal(value, name)
    except MatmulModelError as error:
        raise CollectiveError(str(error)) from error


def _slug(value: object, name: str) -> str:
    _require(
        type(value) is str and _SLUG.fullmatch(value) is not None,
        f"{name} must be a lowercase slug",
    )
    return value


@dataclass(frozen=True)
class Source:
    """One public page that declared inputs cite."""

    key: str
    title: str
    url: str
    read_on: str

    def __post_init__(self) -> None:
        _slug(self.key, "a source key")
        _text(self.title, f"{self.key} title", 160)
        _text(self.url, f"{self.key} url", 200)
        _require(self.url.startswith("https://"), f"{self.key} url must be https")
        _require(
            type(self.read_on) is str and _DATE.fullmatch(self.read_on) is not None,
            f"{self.key} read_on must be a YYYY-MM-DD date",
        )

    def to_mapping(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "read_on": self.read_on}


@dataclass(frozen=True)
class Declared:
    """One declared input: its value, its status, its source and the words it states."""

    value: object
    status: str
    source: str
    states: str

    def __post_init__(self) -> None:
        _require(self.status == STATUS, f"status must be {STATUS!r}")
        _slug(self.source, "a cited source")
        _text(self.states, "states")
        _require(
            type(self.value) is int or type(self.value) is str,
            "a declared value is an integer or a decimal string",
        )

    def count(self, name: str, high: int) -> int:
        _require(type(self.value) is int, f"{name} must be an integer")
        return require_int(self.value, name, 1, high)

    def rate(self, name: str) -> Fraction:
        return _decimal(self.value, name)

    def to_mapping(self) -> dict[str, object]:
        return {
            "value": self.value,
            "status": self.status,
            "source": self.source,
            "states": self.states,
        }


@dataclass(frozen=True)
class LatencyInputs:
    """The declared latency of one step on NVLink and on the network."""

    nvlink_step_microseconds: Declared
    network_step_microseconds: Declared

    def __post_init__(self) -> None:
        for item in (self.nvlink_step_microseconds, self.network_step_microseconds):
            _require(type(item) is Declared, "a latency must be Declared")
        # Both properties parse their decimal, so this also checks each value.
        _require(
            self.network >= self.nvlink,
            "a network step must not be faster than an NVLink step",
        )

    @property
    def nvlink(self) -> Fraction:
        return self.nvlink_step_microseconds.rate("nvlink_step_microseconds")

    @property
    def network(self) -> Fraction:
        return self.network_step_microseconds.rate("network_step_microseconds")

    def to_mapping(self) -> dict[str, object]:
        return {
            "nvlink_step_microseconds": self.nvlink_step_microseconds.to_mapping(),
            "network_step_microseconds": self.network_step_microseconds.to_mapping(),
        }


@dataclass(frozen=True)
class System:
    """One declared GPU node type and the network between its nodes."""

    key: str
    name: str
    nvlink_generation: int
    infiniband_rate: str
    inputs: Mapping[str, Declared]

    def __post_init__(self) -> None:
        _slug(self.key, "a system key")
        _text(self.name, f"{self.key} name", 120)
        _require(
            type(self.nvlink_generation) is int
            and self.nvlink_generation in NVLINK_GENERATIONS,
            f"nvlink_generation must be one of {NVLINK_GENERATIONS}",
        )
        _require(
            self.infiniband_rate in INFINIBAND_RATES,
            f"infiniband_rate must be one of {tuple(INFINIBAND_RATES)}",
        )
        _require(
            set(self.inputs) == set(_COUNT_INPUTS) | set(_RATE_INPUTS)
            and all(type(item) is Declared for item in self.inputs.values()),
            f"{self.key} must declare each input once",
        )
        for name, high in _COUNT_LIMITS.items():
            self.inputs[name].count(name, high)
        _require(
            self.gpus_per_node == GPUS_PER_NODE,
            f"{self.key} must declare {GPUS_PER_NODE} GPUs per node",
        )
        links = self.nvlink_links_per_gpu
        link = self.rate("nvlink_link_gb_per_second_each_direction")
        total = self.rate("nvlink_gpu_gb_per_second")
        _require(
            links * link * 2 == total,
            f"{self.key}: links x link rate each way x 2 must equal the per-GPU "
            "NVLink rate",
        )
        _require(
            self.rate("nvswitch_gpu_to_gpu_gb_per_second") == total,
            f"{self.key}: the NVSwitch GPU-to-GPU rate must equal the NVLink rate",
        )
        _require(
            self.rate("port_gbit_per_second") == INFINIBAND_RATES[self.infiniband_rate],
            f"{self.key}: {self.infiniband_rate} names a 4x port rate of "
            f"{INFINIBAND_RATES[self.infiniband_rate]} Gb/s",
        )

    def rate(self, name: str) -> Fraction:
        _require(name in _RATE_INPUTS, f"unknown rate {name}")
        return self.inputs[name].rate(name)

    def _count(self, name: str) -> int:
        return self.inputs[name].count(name, _COUNT_LIMITS[name])

    @property
    def gpus_per_node(self) -> int:
        return self._count("gpus_per_node")

    @property
    def nvlink_links_per_gpu(self) -> int:
        return self._count("nvlink_links_per_gpu")

    @property
    def ports_per_node(self) -> int:
        return self._count("ports_per_node")

    @property
    def nvlink_bytes_per_second(self) -> Fraction:
        """One GPU's NVLink rate in one direction, in bytes per second."""

        link = self.rate("nvlink_link_gb_per_second_each_direction")
        return self.nvlink_links_per_gpu * link * GIGA

    @property
    def port_bytes_per_second(self) -> Fraction:
        """One InfiniBand port's rate in one direction, in bytes per second."""

        return self.rate("port_gbit_per_second") * GIGA / 8

    @property
    def node_network_bytes_per_second(self) -> Fraction:
        """All ports of one node together, in one direction, in bytes per second."""

        return self.ports_per_node * self.port_bytes_per_second

    def to_mapping(self) -> dict[str, object]:
        return {
            "key": self.key,
            "name": self.name,
            "nvlink_generation": self.nvlink_generation,
            "infiniband_rate": self.infiniband_rate,
            **{name: self.inputs[name].to_mapping() for name in sorted(self.inputs)},
        }


@dataclass(frozen=True)
class CollectiveModelConfig:
    """Every declared input of the topology model, and the grid that it covers."""

    name: str
    statement: str
    element_bytes: int
    node_counts: tuple[int, ...]
    message_bytes: tuple[int, ...]
    sources: tuple[Source, ...]
    latency: LatencyInputs
    systems: tuple[System, ...]

    def __post_init__(self) -> None:
        _slug(self.name, "config name")
        _text(self.statement, "statement")
        require_int(self.element_bytes, "element_bytes", 1, 16)
        _require(
            type(self.node_counts) is tuple
            and 1 <= len(self.node_counts) <= 8
            and all(type(n) is int and 1 <= n <= MAX_NODES for n in self.node_counts)
            and list(self.node_counts) == sorted(set(self.node_counts))
            and self.node_counts[0] == 1,
            f"node_counts must be up to 8 increasing counts in [1, {MAX_NODES}], "
            "starting at one node",
        )
        _require(
            type(self.message_bytes) is tuple
            and 1 <= len(self.message_bytes) <= 32
            and all(
                type(size) is int
                and 1 <= size <= MAX_MESSAGE_BYTES
                and size % self.element_bytes == 0
                for size in self.message_bytes
            )
            and list(self.message_bytes) == sorted(set(self.message_bytes)),
            "message_bytes must be up to 32 increasing sizes of whole elements, "
            f"at most {MAX_MESSAGE_BYTES}",
        )
        keys = [source.key for source in self.sources]
        _require(bool(keys) and len(set(keys)) == len(keys), "sources must not repeat")
        _require(type(self.latency) is LatencyInputs, "latency must be LatencyInputs")
        _require(
            type(self.systems) is tuple
            and 1 <= len(self.systems) <= 4
            and all(type(system) is System for system in self.systems)
            and len({system.key for system in self.systems}) == len(self.systems),
            "systems must hold 1 to 4 systems with distinct keys",
        )
        cited = [
            self.latency.nvlink_step_microseconds.source,
            self.latency.network_step_microseconds.source,
        ]
        for system in self.systems:
            cited += [item.source for item in system.inputs.values()]
        missing = sorted(set(cited) - set(keys))
        _require(not missing, f"inputs cite sources that the table lacks: {missing}")
        unused = sorted(set(keys) - set(cited))
        _require(not unused, f"the table lists sources that no input cites: {unused}")

    def system(self, key: str) -> System:
        for system in self.systems:
            if system.key == key:
                return system
        raise CollectiveError(f"the config declares no system {key!r}")

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "element_bytes": self.element_bytes,
            "node_counts": list(self.node_counts),
            "message_bytes": list(self.message_bytes),
            "sources": {source.key: source.to_mapping() for source in self.sources},
            "latency": self.latency.to_mapping(),
            "systems": [system.to_mapping() for system in self.systems],
        }


def _declared(value: object, label: str) -> Declared:
    item = _object(value, _DECLARED_FIELDS, label)
    return Declared(item["value"], item["status"], item["source"], item["states"])


def parse_config(value: object) -> CollectiveModelConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _object(value, _CONFIG_FIELDS, "config")
    _require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    for field in ("node_counts", "message_bytes", "systems"):
        _require(type(config[field]) is list, f"{field} must be a JSON array")
    sources = config["sources"]
    _require(isinstance(sources, Mapping) and sources, "sources must be an object")
    latency = _object(config["latency"], _LATENCY_FIELDS, "latency")
    systems = []
    for item in config["systems"]:
        system = _object(item, _SYSTEM_FIELDS, "system")
        systems.append(
            System(
                key=system["key"],
                name=system["name"],
                nvlink_generation=system["nvlink_generation"],
                infiniband_rate=system["infiniband_rate"],
                inputs={
                    name: _declared(system[name], f"{system['key']} {name}")
                    for name in (*_COUNT_INPUTS, *_RATE_INPUTS)
                },
            )
        )
    return CollectiveModelConfig(
        name=config["name"],
        statement=config["statement"],
        element_bytes=config["element_bytes"],
        node_counts=tuple(config["node_counts"]),
        message_bytes=tuple(config["message_bytes"]),
        sources=tuple(
            Source(key, **_object(item, _SOURCE_FIELDS, f"source {key}"))
            for key, item in sources.items()
        ),
        latency=LatencyInputs(
            _declared(latency["nvlink_step_microseconds"], "nvlink latency"),
            _declared(latency["network_step_microseconds"], "network latency"),
        ),
        systems=tuple(systems),
    )


def read_config(path: Path) -> tuple[bytes, CollectiveModelConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise CollectiveError(str(error)) from error
    try:
        return payload, parse_config(decoded)
    except TypeError as error:
        raise CollectiveError(f"invalid config: {error}") from error


def load_config(path: Path) -> CollectiveModelConfig:
    return read_config(path)[1]


def config_sha256(payload: bytes) -> str:
    """Return the SHA-256 of the config file bytes.

    A report records the digest of the canonical config mapping instead, so
    that the layout of the file cannot change it. The two digests differ.
    """

    if type(payload) is not bytes:
        raise TypeError("payload must be bytes")
    return sha256(payload).hexdigest()
