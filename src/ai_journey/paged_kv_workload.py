"""Request lengths for the Day 86 lab: declared means and seeded synthetic draws.

Figure 11 of the paper gives the mean prompt and output lengths of ShareGPT
and Alpaca, not the full distributions. This module builds two length sets
for each dataset from those declared means:

* ``mean``: every request has the mean prompt and output length, rounded
  half to even (ShareGPT 161 and 338, Alpaca 19 and 58).
* ``synthetic``: each prompt length is uniform on [1, 2m - 1] and each
  output length is uniform on [1, 2n - 1], where m and n are the rounded
  means, so the expected lengths equal the means. The draws are synthetic.
  They do not follow the long tails that Figure 11 draws.

A draw takes 64-bit words from SHA-256 of ``day86:<label>:<seed>:<counter>``
and refuses each word at or above the largest multiple of the span below
2**64, so every value in the range is equally likely and any host can redraw
it with hashlib alone. An output length counts the tokens that a request
stores in the KV cache after its prompt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256

from .matmul_model_traffic import ratio_mapping
from .paged_kv_blocks import MAX_TOKEN_ID, PagedKVError, require_int, require_name
from .paged_kv_config import PagedKVConfig, Workload
from .paged_kv_scheduler import Request

STREAM_PREFIX = "day86"
MEAN = "mean"
SYNTHETIC = "synthetic"
KINDS = (MEAN, SYNTHETIC)
MAX_DRAWS = 1 << 16
SYNTHETIC_RULE = (
    "prompt ~ uniform[1, 2m - 1] and output ~ uniform[1, 2n - 1], where m and n "
    "are the declared means of Figure 11 rounded half to even; 64-bit words of "
    "SHA-256(day86:<workload>:<field>:<seed>:<counter>), 4 to a digest, with "
    "each word at or above the largest multiple of the span refused"
)


def _words(label: str, seed: int):
    counter = 0
    while True:
        digest = sha256(f"{STREAM_PREFIX}:{label}:{seed}:{counter}".encode()).digest()
        for start in range(0, 32, 8):
            yield int.from_bytes(digest[start : start + 8], "big")
        counter += 1


def uniform_draws(
    label: str, seed: int, low: int, high: int, count: int
) -> tuple[int, ...]:
    """Draw ``count`` integers uniform on [low, high] from one labelled stream."""

    if type(label) is not str or not label.isascii() or not label.isprintable():
        raise PagedKVError("label must be printable ASCII text")
    require_int(seed, "seed", 0, (1 << 32) - 1)
    require_int(low, "low", 0, MAX_TOKEN_ID)
    require_int(high, "high", low, MAX_TOKEN_ID)
    require_int(count, "count", 1, MAX_DRAWS)
    span = high - low + 1
    limit = (1 << 64) // span * span
    values = []
    for word in _words(label, seed):
        if word < limit:
            values.append(low + word % span)
            if len(values) == count:
                return tuple(values)
    raise AssertionError("the stream is endless")


@dataclass(frozen=True)
class RequestShape:
    """The prompt tokens and the stored output tokens of one request."""

    prompt_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        require_int(self.prompt_tokens, "prompt_tokens", 1, 1 << 20)
        require_int(self.output_tokens, "output_tokens", 1, 1 << 20)

    @property
    def final_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


def _stats(values: list[int]) -> dict[str, object]:
    return {
        "min": min(values),
        "max": max(values),
        "mean": ratio_mapping(Fraction(sum(values), len(values))),
    }


@dataclass(frozen=True)
class LengthSet:
    """One ordered list of request lengths drawn from one workload."""

    key: str
    workload: str
    kind: str
    shapes: tuple[RequestShape, ...]

    def __post_init__(self) -> None:
        require_name(self.key, "length set key")
        require_name(self.workload, "workload key")
        if self.kind not in KINDS:
            raise PagedKVError(f"kind must be one of {KINDS}")
        if (
            type(self.shapes) is not tuple
            or not 1 <= len(self.shapes) <= MAX_DRAWS
            or any(type(shape) is not RequestShape for shape in self.shapes)
        ):
            raise PagedKVError("shapes must be a tuple of RequestShape")

    def lengths_sha256(self) -> str:
        """Hash the [prompt, output] pairs in order as compact JSON."""

        pairs = [[shape.prompt_tokens, shape.output_tokens] for shape in self.shapes]
        return sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()

    def to_mapping(self) -> dict[str, object]:
        return {
            "key": self.key,
            "workload": self.workload,
            "kind": self.kind,
            "requests": len(self.shapes),
            "prompt_tokens": _stats([shape.prompt_tokens for shape in self.shapes]),
            "output_tokens": _stats([shape.output_tokens for shape in self.shapes]),
            "final_tokens": _stats([shape.final_tokens for shape in self.shapes]),
            "lengths_sha256": self.lengths_sha256(),
        }


def mean_set(workload: Workload, count: int) -> LengthSet:
    """Return ``count`` requests that all have the rounded declared means."""

    require_int(count, "count", 1, MAX_DRAWS)
    shape = RequestShape(workload.prompt_tokens, workload.output_tokens)
    return LengthSet(f"{workload.key}-{MEAN}", workload.key, MEAN, (shape,) * count)


def synthetic_set(
    workload: Workload, seed: int, count: int, max_tokens: int
) -> LengthSet:
    """Draw ``count`` requests with the declared means as expected lengths."""

    prompt_high = 2 * workload.prompt_tokens - 1
    output_high = 2 * workload.output_tokens - 1
    if prompt_high + output_high > max_tokens:
        raise PagedKVError(
            f"{workload.key} draws could exceed the {max_tokens}-token maximum"
        )
    prompts = uniform_draws(f"{workload.key}:prompt", seed, 1, prompt_high, count)
    outputs = uniform_draws(f"{workload.key}:output", seed, 1, output_high, count)
    shapes = tuple(RequestShape(p, o) for p, o in zip(prompts, outputs))
    return LengthSet(f"{workload.key}-{SYNTHETIC}", workload.key, SYNTHETIC, shapes)


def length_sets(config: PagedKVConfig) -> tuple[LengthSet, ...]:
    """Return the mean and synthetic sets of each declared workload, in order."""

    if type(config) is not PagedKVConfig:
        raise TypeError("config must be PagedKVConfig")
    count = config.synthetic_requests
    maximum = config.model.max_sequence_tokens
    sets = []
    for workload in config.workloads:
        sets.append(mean_set(workload, count))
        sets.append(synthetic_set(workload, config.synthetic_seed, count, maximum))
    return tuple(sets)


def scheduler_requests(
    shapes: tuple[RequestShape, ...], arrivals: tuple[int, ...] | None = None
) -> tuple[Request, ...]:
    """Turn lengths into scheduler requests with one sample each.

    Request i stores token ids i * 4096 + position, so every slot of a run
    holds a different id and a misplaced token cannot read back as right.
    """

    if type(shapes) is not tuple or not shapes:
        raise PagedKVError("shapes must be a nonempty tuple")
    if arrivals is None:
        arrivals = (0,) * len(shapes)
    if type(arrivals) is not tuple or len(arrivals) != len(shapes):
        raise PagedKVError("arrivals must give one step for each request")
    requests = []
    for index, (shape, arrival) in enumerate(zip(shapes, arrivals)):
        if shape.final_tokens > 4096:
            raise PagedKVError("a request may store at most 4096 tokens here")
        base = index * 4096
        prompt = tuple(range(base, base + shape.prompt_tokens))
        output = tuple(range(base + shape.prompt_tokens, base + shape.final_tokens))
        requests.append(Request(f"r{index}", prompt, (output,), arrival))
    return tuple(requests)
