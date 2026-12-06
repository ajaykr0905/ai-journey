"""The n-gram drafter returns what the vLLM proposer returns.

The cases of ``test_find_longest_matched_ngram_and_propose_tokens`` and
``test_ngram_proposer`` in ``tests/v1/spec_decode/test_ngram.py`` at vLLM
commit 155488d8 keep their inputs and expected drafts here. A seeded sweep
then compares the port with a direct search over every suffix length and
start.
"""

import random

import pytest

from ai_journey.spec_decode_config import SpecDecodeError
from ai_journey.spec_decode_ngram import (
    NGRAM_RULE,
    VLLM_COMMIT,
    ngram_match,
    propose_ngram,
)


def propose(tokens, min_n, max_n, k, max_model_len=1024):
    return propose_ngram(
        tokens, min_n=min_n, max_n=max_n, k=k, max_model_len=max_model_len
    )


@pytest.mark.parametrize(
    ("tokens", "min_n", "max_n", "k", "expected"),
    [
        ([1, 2, 3, 4, 1, 2, 3, 5, 6], 2, 2, 2, ()),
        ([1, 2, 3, 4, 1, 2, 3], 2, 2, 3, (4, 1, 2)),
        ([1, 2, 3, 4, 1, 2, 3], 2, 2, 2, (4, 1)),
        ([1, 2, 3, 4, 1, 2, 3], 1, 1, 3, (4, 1, 2)),
        ([1, 2, 3, 4, 1, 2, 3], 1, 1, 2, (4, 1)),
        ([1, 3, 6, 2, 3, 4, 1, 2, 3], 2, 2, 3, (4, 1, 2)),
        ([1, 3, 6, 2, 3, 4, 1, 2, 3], 1, 1, 2, (6, 2)),
        ([1, 2, 3, 4, 5], 2, 2, 2, ()),
        ([1, 2, 3, 4, 1, 2, 3], 4, 4, 2, ()),
        ([1, 2, 3, 4, 1, 2, 3], 3, 4, 2, (4, 1)),
        ([2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3, 4], 3, 4, 2, (1, 2)),
        ([3, 4, 5, 2, 3, 4, 1, 2, 3, 4], 2, 4, 2, (1, 2)),
        ([1, 2, 3, 100, 1, 2, 3, 200, 1, 2, 3, 300, 1, 2, 3], 3, 3, 2, (100, 1)),
        ([], 2, 2, 2, ()),
        ([1, 2, 3, 1, 2], 2, 2, 2, (3, 1)),
        ([7, 8, 9, 7, 8], 2, 2, 2, (9, 7)),
    ],
)
def test_the_port_returns_the_drafts_of_the_vllm_tests(
    tokens, min_n, max_n, k, expected
):
    assert propose(tokens, min_n, max_n, k) == expected


def direct(tokens, min_n, max_n, k, max_model_len):
    """The longest suffix that occurs earlier and ends before the last token."""

    total = len(tokens)
    k = min(k, max_model_len - total)
    if total < min_n or k <= 0:
        return ()
    for size in range(min(max_n, total - 1), min_n - 1, -1):
        suffix = list(tokens[total - size :])
        for start in range(total - size):
            if list(tokens[start : start + size]) == suffix:
                follow = start + size
                return tuple(tokens[follow : follow + min(k, total - follow)])
    return ()


def test_a_seeded_sweep_matches_a_direct_search():
    generator = random.Random(88)
    checked = proposed = 0
    for _ in range(3000):
        length = generator.randint(0, 24)
        alphabet = generator.randint(1, 5)
        tokens = [generator.randrange(alphabet) for _ in range(length)]
        min_n = generator.randint(1, 4)
        max_n = generator.randint(min_n, 5)
        k = generator.randint(0, 6)
        limit = generator.randint(1, 30)
        got = propose(tokens, min_n, max_n, k, limit)
        assert got == direct(tokens, min_n, max_n, k, limit), (tokens, min_n, max_n)
        checked += 1
        proposed += bool(got)
    assert checked == 3000 and proposed > 500


def test_a_draft_stops_at_the_context_end_and_at_the_model_length():
    tokens = [5, 6, 5, 6, 5]

    assert propose(tokens, 1, 3, 8) == (6, 5)
    assert propose(tokens, 1, 3, 8, max_model_len=6) == (6,)
    assert propose(tokens, 1, 3, 8, max_model_len=5) == ()
    assert propose(tokens, 1, 3, 0) == ()


def test_the_rule_names_the_vllm_file_and_commit():
    assert len(VLLM_COMMIT) == 40
    assert VLLM_COMMIT in NGRAM_RULE
    assert "vllm/v1/spec_decode/ngram_proposer.py" in NGRAM_RULE


def test_a_window_outside_its_bounds_fails():
    with pytest.raises(SpecDecodeError):
        propose([1, 2], 0, 2, 2)
    with pytest.raises(SpecDecodeError):
        propose([1, 2], 3, 2, 2)
    with pytest.raises(SpecDecodeError):
        propose([1, 2], 1, 2, -1)


def test_the_match_names_the_context_index_of_the_first_draft():
    tokens = [1, 2, 3, 4, 1, 2, 3]

    assert ngram_match(tokens, min_n=2, max_n=2, k=3, max_model_len=64) == (
        3,
        (4, 1, 2),
    )
    assert ngram_match([1, 2, 3], min_n=1, max_n=2, k=3, max_model_len=64) == (-1, ())
