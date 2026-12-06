"""Prompt-lookup (n-gram) drafting, as the vLLM ``ngram`` method does it.

The vLLM page "N-Gram Speculation" (``docs/features/speculative_decoding/
n_gram.md``) enables the method with ``"method": "ngram"``,
``num_speculative_tokens`` and ``prompt_lookup_max``. The proposer is
``_find_longest_matched_ngram_and_propose_tokens`` in
``vllm/v1/spec_decode/ngram_proposer.py``. Both files were read on
2026-12-05 at vLLM commit ``155488d853a0bc42df227dbfc74005b3fd488e94``.
This module ports that function to plain Python, step for step:

1. The context is every token so far: the prompt and the accepted output,
   without draft tokens.
2. Reverse the context. A KMP prefix function over the reversed tokens
   finds, at each earlier position, the longest match of the context
   suffix, capped at ``prompt_lookup_max`` tokens.
3. Keep the longest match. On a tie, keep the earliest occurrence in the
   original order. A match shorter than ``prompt_lookup_min`` proposes
   nothing.
4. Propose the tokens that follow the match: at most ``k``, and never past
   the end of the context or the model length.

A proposal can thus be shorter than ``k``, or empty. The verifier checks
this port against a direct search of its own. Nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Sequence

from .spec_decode_config import SpecDecodeError

VLLM_COMMIT = "155488d853a0bc42df227dbfc74005b3fd488e94"
NGRAM_RULE = (
    "a port of _find_longest_matched_ngram_and_propose_tokens in "
    "vllm/v1/spec_decode/ngram_proposer.py at vLLM commit "
    f"{VLLM_COMMIT}: over the prompt and the accepted output, find the "
    "longest suffix of prompt_lookup_min to prompt_lookup_max tokens that "
    "also occurs earlier and ends before the last token, keep its earliest "
    "occurrence, and propose the at most k tokens that follow it, never past "
    "the context end or max_model_len"
)


def propose_ngram(
    tokens: Sequence[int],
    *,
    min_n: int,
    max_n: int,
    k: int,
    max_model_len: int,
) -> tuple[int, ...]:
    """Return the draft tokens that follow the longest earlier suffix match."""

    return ngram_match(
        tokens, min_n=min_n, max_n=max_n, k=k, max_model_len=max_model_len
    )[1]


def ngram_match(
    tokens: Sequence[int],
    *,
    min_n: int,
    max_n: int,
    k: int,
    max_model_len: int,
) -> tuple[int, tuple[int, ...]]:
    """Return the context index of the first draft token, and the drafts.

    The index is -1 when there is no draft. A report uses it to tell a draft
    from the prompt from a draft from the generated output.
    """

    if not 1 <= min_n <= max_n or k < 0 or max_model_len < 1:
        raise SpecDecodeError("propose_ngram needs 1 <= min_n <= max_n and k >= 0")
    total = len(tokens)
    if total < min_n:
        return -1, ()
    k = min(k, max_model_len - total)
    if k <= 0:
        return -1, ()
    reverse = tokens[::-1]
    # lps[i] is the longest proper prefix of reverse[: i + 1] that is also
    # its suffix, kept for the first max_n positions only.
    lps = [0] * max_n
    longest = 0
    position = 0
    previous = 0
    index = 1
    while index < total:
        if reverse[previous] == reverse[index]:
            previous += 1
            # ">=" moves a tie to the later reversed index, which is the
            # earlier occurrence in the original order.
            if previous >= longest:
                longest = previous
                position = index
            if index < max_n:
                lps[index] = previous
            if previous == max_n:
                previous = lps[max_n - 1]
            index += 1
        elif previous != 0:
            previous = lps[previous - 1]
        else:
            index += 1
    if longest < min_n:
        return -1, ()
    start = total - 1 - position + longest
    k = min(k, total - start)
    return start, tuple(tokens[start : start + k])
