"""The seeded Day 88 request mix: repetitive prompts and prompts of distinct tokens.

Prompt lookup can only propose a token that the context already holds. So
the mix declares two kinds of request, in alternation:

- ``repetitive`` (even index): the prompt repeats one unit of distinct
  tokens until it reaches its length, as a log line or a code template
  repeats. The n-gram drafter finds a match in the prompt at once;
- ``distinct`` (odd index): every prompt token is different, so no n-gram
  of the prompt repeats inside the prompt. A match can come only from the
  tokens that the target generates.

Each length and each token is one SHA-256 draw of ``serve_load_mix.draw``
over the seed, the request index and a field name. For distinct tokens,
each draw is an index into the vocabulary ids that are still free, in
increasing order. The mix is thus a pure function of the config, and the
verifier draws it again without torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .memory_access_plan import canonical_json_bytes
from .serve_load_mix import LoadRequest, draw
from .spec_decode_config import SpecDecodeConfig

KINDS = ("repetitive", "distinct")
MIX_RULE = (
    "value = low + (the first 8 bytes of SHA-256(f'{seed}:{index}:{field}'), "
    "a big-endian integer) mod (high - low + 1); request i is repetitive when "
    "i is even, else distinct; fields prompt_tokens, output_tokens, "
    "unit_tokens (repetitive only) and token-{position}; a token-{position} "
    "draw in [0, free - 1] picks from the still free vocabulary ids in "
    "increasing order; a repetitive prompt repeats its unit of unit_tokens "
    "distinct ids up to prompt_tokens; a distinct prompt draws prompt_tokens "
    "distinct ids"
)


@dataclass(frozen=True)
class MixRequest:
    """One request of the mix: its kind, prompt tokens and output length."""

    index: int
    kind: str
    prompt: tuple[int, ...]
    output_tokens: int

    @property
    def request_id(self) -> str:
        return f"r{self.index:03d}"

    def load_request(self) -> LoadRequest:
        """The Day 87 record, so its reference helpers serve this request."""

        return LoadRequest(self.index, self.prompt, self.output_tokens)

    def to_mapping(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "kind": self.kind,
            "prompt": list(self.prompt),
            "output_tokens": self.output_tokens,
        }


def distinct_tokens(seed: int, index: int, count: int, vocab: int) -> tuple[int, ...]:
    """Draw ``count`` different vocabulary ids for request ``index``."""

    free = list(range(vocab))
    chosen = []
    for position in range(count):
        pick = draw(seed, index, f"token-{position}", 0, len(free) - 1)
        chosen.append(free.pop(pick))
    return tuple(chosen)


def build_mix(config: SpecDecodeConfig) -> tuple[MixRequest, ...]:
    """Draw every request of the declared mix."""

    if not isinstance(config, SpecDecodeConfig):
        raise TypeError("config must be a SpecDecodeConfig")
    spec = config.requests
    vocab = config.target.vocab_size
    requests = []
    for index in range(spec.count):
        length = draw(
            spec.seed,
            index,
            "prompt_tokens",
            spec.min_prompt_tokens,
            spec.max_prompt_tokens,
        )
        output = draw(
            spec.seed,
            index,
            "output_tokens",
            spec.min_output_tokens,
            spec.max_output_tokens,
        )
        if index % 2 == 0:
            unit = draw(
                spec.seed,
                index,
                "unit_tokens",
                spec.min_unit_tokens,
                spec.max_unit_tokens,
            )
            pattern = distinct_tokens(spec.seed, index, unit, vocab)
            prompt = tuple(pattern[position % unit] for position in range(length))
            kind = KINDS[0]
        else:
            prompt = distinct_tokens(spec.seed, index, length, vocab)
            kind = KINDS[1]
        requests.append(MixRequest(index, kind, prompt, output))
    return tuple(requests)


def mix_sha256(requests: tuple[MixRequest, ...]) -> str:
    """SHA-256 of the canonical JSON list of every request."""

    return sha256(
        canonical_json_bytes([request.to_mapping() for request in requests])
    ).hexdigest()
