"""The seeded Day 88 mix alternates repetitive prompts and distinct prompts."""

from pathlib import Path

import pytest

from ai_journey.serve_load_mix import LoadRequest, draw
from ai_journey.spec_decode_config import load_config
from ai_journey.spec_decode_mix import (
    KINDS,
    build_mix,
    distinct_tokens,
    mix_sha256,
)
from test_spec_decode_config import small_config

ROOT = Path(__file__).resolve().parents[1]
PINNED = load_config(ROOT / "config/day-88-spec-decode.json")
# A change of the draw rule or of the pinned config changes this digest.
PINNED_MIX_SHA256 = "c54f44063f1801bd79e6a2d6e603c988aab3837489cdef51fb3451ef02c77640"


def period(prompt):
    """The shortest unit whose repetition gives the prompt."""

    return next(
        size
        for size in range(1, len(prompt) + 1)
        if all(prompt[i] == prompt[i % size] for i in range(len(prompt)))
    )


def test_the_pinned_mix_has_a_fixed_digest_and_declared_bounds():
    requests = build_mix(PINNED)
    spec = PINNED.requests

    assert len(requests) == spec.count == 16
    assert [request.kind for request in requests] == list(KINDS) * 8
    assert all(
        spec.min_prompt_tokens <= len(request.prompt) <= spec.max_prompt_tokens
        and spec.min_output_tokens <= request.output_tokens <= spec.max_output_tokens
        and all(0 <= token < PINNED.target.vocab_size for token in request.prompt)
        for request in requests
    )
    assert mix_sha256(requests) == PINNED_MIX_SHA256
    assert build_mix(PINNED) == requests


def test_a_repetitive_prompt_repeats_one_unit_of_distinct_tokens():
    spec = PINNED.requests

    for request in build_mix(PINNED)[::2]:
        unit = period(request.prompt)
        drawn = draw(
            spec.seed,
            request.index,
            "unit_tokens",
            spec.min_unit_tokens,
            spec.max_unit_tokens,
        )
        assert unit == drawn
        assert len(set(request.prompt[:unit])) == unit
        assert len(request.prompt) >= 2 * unit


def test_a_distinct_prompt_repeats_no_token():
    for request in build_mix(PINNED)[1::2]:
        assert len(set(request.prompt)) == len(request.prompt)


def test_distinct_tokens_picks_from_the_free_ids_in_increasing_order():
    free = list(range(10))
    expected = []
    for position in range(4):
        expected.append(free.pop(draw(5, 0, f"token-{position}", 0, len(free) - 1)))

    assert distinct_tokens(5, 0, 4, 10) == tuple(expected)
    assert sorted(distinct_tokens(5, 0, 4, 4)) == [0, 1, 2, 3]


def test_each_request_converts_to_the_day_87_record():
    request = build_mix(small_config())[1]

    assert request.load_request() == LoadRequest(
        request.index, request.prompt, request.output_tokens
    )
    assert request.request_id == "r001"
    assert request.to_mapping()["kind"] == "distinct"


def test_the_mix_needs_a_config():
    with pytest.raises(TypeError):
        build_mix({"requests": {}})
