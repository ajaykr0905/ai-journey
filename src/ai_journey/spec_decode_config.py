"""Strict loader of the declared inputs of the Day 88 speculative decoding lab.

``config/day-88-spec-decode.json`` declares five things:

- the target model and the draft model: two seeded, untrained decoders of
  ``transformer_lab``, with the fields of the Day 87 ``ModelSpec``. The
  draft must share the vocabulary of the target and hold fewer parameters;
- the n-gram drafter: ``prompt_lookup_min`` and ``prompt_lookup_max``, the
  two keys of the vLLM ``ngram`` method;
- the seeded request mix: a count, the bounds of the prompt, unit and
  output lengths. Requests alternate between a repetitive prompt and a
  prompt of distinct tokens;
- the timing sweep: the draft lengths ``k``, the devices, the CPU threads,
  the warmup and timed repeats and the run budget.

The loader refuses a missing or unknown field at every level and a bool as
an integer. One KV slot holds one prompt and its whole output, so the
longest prompt plus the longest output must fit both model contexts.
Nothing here imports torch, so the verifier can load a config on any host.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields
from .memory_access_plan import canonical_json_bytes
from .serve_load_config import ModelSpec, ServeLoadError

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 16 * 1024
DEVICES = ("cpu", "mps")
MAX_SEED = 2**32 - 1
MAX_REQUESTS = 64
MAX_TOKENS = 512
MAX_DRAFT_LENGTHS = 4
MAX_DRAFT_TOKENS = 16
MAX_NGRAM = 8
MAX_THREADS = 16
MAX_WARMUP = 10
MIN_REPEATS = 3
MAX_REPEATS = 25
MAX_RUNTIME_SECONDS = 900
# TPOT divides the time after the first token by the tokens after it, so
# each request needs a second output token.
MIN_OUTPUT_TOKENS = 2
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_CONFIG_FIELDS = {
    "schema_version",
    "name",
    "statement",
    "target",
    "draft",
    "ngram",
    "requests",
    "load",
}
_MODEL_FIELDS = {
    "seed",
    "vocab_size",
    "block_size",
    "embedding_dim",
    "head_count",
    "layer_count",
    "feed_forward_expansion",
}
_NGRAM_FIELDS = {"prompt_lookup_min", "prompt_lookup_max"}
_REQUEST_FIELDS = {
    "seed",
    "count",
    "min_prompt_tokens",
    "max_prompt_tokens",
    "min_unit_tokens",
    "max_unit_tokens",
    "min_output_tokens",
    "max_output_tokens",
}
_LOAD_FIELDS = {
    "draft_tokens",
    "devices",
    "cpu_threads",
    "warmup",
    "repeats",
    "max_runtime_seconds",
}


class SpecDecodeError(ValueError):
    """Raised when a Day 88 input, run or report breaks its contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpecDecodeError(message)


def _count(value: object, name: str, low: int, high: int) -> int:
    _require(
        type(value) is int and low <= value <= high,
        f"{name} must be an integer in [{low}, {high}]",
    )
    return value


def _object(value: object, expected: set[str], label: str) -> Mapping:
    try:
        return _fields(value, expected, label)
    except KernelLaunchError as error:
        raise SpecDecodeError(str(error)) from error


def parameter_count(spec: ModelSpec) -> int:
    """Parameters of a ``transformer_lab`` decoder, from its shape alone.

    The closed form is that of ``transformer_lab.expected_parameter_count``,
    which needs torch to import. The loader needs the count to check that
    the draft is the smaller model.
    """

    width, expansion = spec.embedding_dim, spec.feed_forward_expansion
    embeddings_and_head = width * (2 * spec.vocab_size + spec.block_size)
    per_block = (4 + 2 * expansion) * width**2 + (9 + expansion) * width
    return embeddings_and_head + spec.layer_count * per_block + 2 * width


def _model(value: object, label: str) -> ModelSpec:
    item = _object(value, _MODEL_FIELDS, label)
    try:
        return ModelSpec(**item)
    except ServeLoadError as error:
        raise SpecDecodeError(f"{label}: {error}") from error


@dataclass(frozen=True)
class NgramSpec:
    """The window of the n-gram drafter, as vLLM's ``ngram`` method names it.

    The drafter matches the longest suffix of ``prompt_lookup_min`` to
    ``prompt_lookup_max`` tokens that occurs earlier in the context.
    """

    prompt_lookup_min: int
    prompt_lookup_max: int

    def __post_init__(self) -> None:
        _count(self.prompt_lookup_min, "prompt_lookup_min", 1, MAX_NGRAM)
        _count(
            self.prompt_lookup_max,
            "prompt_lookup_max",
            self.prompt_lookup_min,
            MAX_NGRAM,
        )

    def to_mapping(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in sorted(_NGRAM_FIELDS)}


@dataclass(frozen=True)
class RequestSpec:
    """The seeded mix: request count and the bounds of each length draw.

    Request ``i`` is repetitive when ``i`` is even: its prompt repeats one
    unit of distinct tokens. Every other prompt holds distinct tokens, so no
    n-gram repeats inside it. Each repetitive prompt holds at least two
    whole units.
    """

    seed: int
    count: int
    min_prompt_tokens: int
    max_prompt_tokens: int
    min_unit_tokens: int
    max_unit_tokens: int
    min_output_tokens: int
    max_output_tokens: int

    def __post_init__(self) -> None:
        _count(self.seed, "request seed", 0, MAX_SEED)
        _count(self.count, "request count", 2, MAX_REQUESTS)
        _count(self.min_prompt_tokens, "min_prompt_tokens", 2, MAX_TOKENS)
        _count(
            self.max_prompt_tokens,
            "max_prompt_tokens",
            self.min_prompt_tokens,
            MAX_TOKENS,
        )
        _count(self.min_unit_tokens, "min_unit_tokens", 1, MAX_TOKENS)
        _count(
            self.max_unit_tokens,
            "max_unit_tokens",
            self.min_unit_tokens,
            MAX_TOKENS,
        )
        _require(
            2 * self.max_unit_tokens <= self.min_prompt_tokens,
            "each repetitive prompt must hold two whole units: "
            "2 * max_unit_tokens <= min_prompt_tokens",
        )
        _count(
            self.min_output_tokens, "min_output_tokens", MIN_OUTPUT_TOKENS, MAX_TOKENS
        )
        _count(
            self.max_output_tokens,
            "max_output_tokens",
            self.min_output_tokens,
            MAX_TOKENS,
        )

    def to_mapping(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in sorted(_REQUEST_FIELDS)}


@dataclass(frozen=True)
class LoadPlan:
    """The draft lengths, the devices and the repeats of one run.

    The CPU always runs. ``mps`` runs only when torch reports it, and a
    report names a device that did not run.
    """

    draft_tokens: tuple[int, ...]
    devices: tuple[str, ...]
    cpu_threads: int
    warmup: int
    repeats: int
    max_runtime_seconds: int

    def __post_init__(self) -> None:
        lengths = self.draft_tokens
        _require(
            type(lengths) is tuple
            and 1 <= len(lengths) <= MAX_DRAFT_LENGTHS
            and all(
                type(value) is int and 1 <= value <= MAX_DRAFT_TOKENS
                for value in lengths
            )
            and list(lengths) == sorted(set(lengths)),
            f"draft_tokens must be 1 to {MAX_DRAFT_LENGTHS} increasing integers "
            f"in [1, {MAX_DRAFT_TOKENS}]",
        )
        devices = self.devices
        _require(
            type(devices) is tuple
            and bool(devices)
            and devices[0] == "cpu"
            and all(type(device) is str for device in devices)
            and devices == tuple(device for device in DEVICES if device in devices)
            and len(set(devices)) == len(devices),
            f"devices must start with cpu and list each of {DEVICES} once, in order",
        )
        _count(self.cpu_threads, "cpu_threads", 1, MAX_THREADS)
        _count(self.warmup, "warmup", 0, MAX_WARMUP)
        _count(self.repeats, "repeats", MIN_REPEATS, MAX_REPEATS)
        _count(self.max_runtime_seconds, "max_runtime_seconds", 1, MAX_RUNTIME_SECONDS)

    def to_mapping(self) -> dict[str, object]:
        return {
            "draft_tokens": list(self.draft_tokens),
            "devices": list(self.devices),
            "cpu_threads": self.cpu_threads,
            "warmup": self.warmup,
            "repeats": self.repeats,
            "max_runtime_seconds": self.max_runtime_seconds,
        }


@dataclass(frozen=True)
class SpecDecodeConfig:
    """Every declared input of the lab and the sweep that it runs."""

    name: str
    statement: str
    target: ModelSpec
    draft: ModelSpec
    ngram: NgramSpec
    requests: RequestSpec
    load: LoadPlan

    def __post_init__(self) -> None:
        _require(
            type(self.name) is str and _SLUG.fullmatch(self.name) is not None,
            "config name must be a lowercase slug",
        )
        statement = self.statement
        _require(
            type(statement) is str
            and 0 < len(statement) <= 800
            and statement == statement.strip()
            and statement.isascii()
            and statement.isprintable(),
            "statement must be printable ASCII text of at most 800 characters",
        )
        _require(
            type(self.target) is ModelSpec
            and type(self.draft) is ModelSpec
            and type(self.ngram) is NgramSpec
            and type(self.requests) is RequestSpec
            and type(self.load) is LoadPlan,
            "the config needs two models, an n-gram window, requests and a load plan",
        )
        _require(
            self.draft.vocab_size == self.target.vocab_size,
            "the draft must share the vocabulary of the target",
        )
        _require(
            parameter_count(self.draft) < parameter_count(self.target),
            "the draft must hold fewer parameters than the target",
        )
        _require(
            self.slot_tokens <= min(self.target.block_size, self.draft.block_size),
            "the longest prompt plus the longest output must fit both block sizes",
        )
        _require(
            self.requests.max_prompt_tokens <= self.target.vocab_size,
            "a prompt of distinct tokens needs max_prompt_tokens <= vocab_size",
        )

    @property
    def slot_tokens(self) -> int:
        """Tokens one KV slot reserves: the longest prompt and output."""

        return self.requests.max_prompt_tokens + self.requests.max_output_tokens

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "statement": self.statement,
            "target": self.target.to_mapping(),
            "draft": self.draft.to_mapping(),
            "ngram": self.ngram.to_mapping(),
            "requests": self.requests.to_mapping(),
            "load": self.load.to_mapping(),
        }

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON mapping, so file layout does not matter."""

        return sha256(canonical_json_bytes(self.to_mapping())).hexdigest()


def parse_config(value: object) -> SpecDecodeConfig:
    """Build the config from decoded JSON, refusing every unknown field."""

    config = _object(value, _CONFIG_FIELDS, "config")
    _require(
        type(config["schema_version"]) is int
        and config["schema_version"] == SCHEMA_VERSION,
        "unsupported config schema_version",
    )
    ngram = _object(config["ngram"], _NGRAM_FIELDS, "ngram")
    requests = _object(config["requests"], _REQUEST_FIELDS, "requests")
    load = _object(config["load"], _LOAD_FIELDS, "load")
    for field in ("draft_tokens", "devices"):
        _require(type(load[field]) is list, f"{field} must be a JSON array")
    try:
        return SpecDecodeConfig(
            name=config["name"],
            statement=config["statement"],
            target=_model(config["target"], "target"),
            draft=_model(config["draft"], "draft"),
            ngram=NgramSpec(**ngram),
            requests=RequestSpec(**requests),
            load=LoadPlan(
                **{
                    **load,
                    "draft_tokens": tuple(load["draft_tokens"]),
                    "devices": tuple(load["devices"]),
                }
            ),
        )
    except TypeError as error:
        raise SpecDecodeError(f"invalid config: {error}") from error


def read_config(path: Path) -> tuple[bytes, SpecDecodeConfig]:
    """Read one bounded, duplicate-free config file; return its bytes and model."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label="config")
        decoded = loads_strict(payload, label="config")
    except KernelLaunchError as error:
        raise SpecDecodeError(str(error)) from error
    return payload, parse_config(decoded)


def load_config(path: Path) -> SpecDecodeConfig:
    return read_config(path)[1]
