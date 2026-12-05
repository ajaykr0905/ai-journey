"""Seeded draws of Algorithm 1 that check Equation (1) and Theorem 3.5.

Each cell of the grid runs ``steps`` steps of Algorithm 1 with k draft tokens.
The target p is the declared distribution, and the draft q moves 1 - alpha of
probability from one token to another, so sum(min(p, q)) = alpha exactly. p
and q do not depend on the context, so the acceptances are i.i.d., as
Section 3.1 assumes.

Every draw is exact. The probabilities share one denominator D, so each one
is an integer weight over D. A uniform integer in [0, m) comes from 32-bit
words of SHA-256 counter blocks, with rejection of the top partial range, so
it has no modulo bias. A draft token x is kept when a uniform integer in
[0, Q(x)) is below min(P(x), Q(x)): that happens with probability
min(1, p(x) / q(x)) exactly. A step draws the drafts in order and stops at
the first rejection, since Algorithm 1 discards every draft after it.

Three checks compare the draws with the exact values, each at the declared
bound z, in exact fractions:

- the mean tokens per step against E(k, alpha), with the variance of the
  capped geometric law: (mean - E)**2 * N / var <= z**2;
- the accepted share of the checked drafts against alpha;
- the count of each token in the first N output tokens against N p. The
  output stream follows p (Appendix A.1), so the first N tokens are N
  independent draws from p.

The draws are a simulation, not a measurement, and nothing is timed.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from fractions import Fraction
from hashlib import sha256
from math import lcm

from .matmul_model_traffic import ratio_mapping
from .spec_theory_acceptance import closed_form_tokens
from .spec_theory_config import (
    AcceptanceGrid,
    SimulationSpec,
    decimal_text,
    require,
)

STREAM_LABEL = "ai-journey-spec-theory"
WORD_BITS = 32


def words(label: str, seed: int) -> Iterator[int]:
    """32-bit big-endian words of SHA-256('<STREAM_LABEL>:<label>:<seed>:<n>')."""

    counter = 0
    while True:
        block = sha256(f"{STREAM_LABEL}:{label}:{seed}:{counter}".encode()).digest()
        for start in range(0, 32, 4):
            yield int.from_bytes(block[start : start + 4], "big")
        counter += 1


def uniform(stream: Iterator[int], size: int) -> int:
    """A uniform integer in [0, size), by rejection of the top partial range."""

    require(type(size) is int and 1 <= size < 1 << WORD_BITS, "size out of range")
    limit = ((1 << WORD_BITS) // size) * size
    while True:
        word = next(stream)
        if word < limit:
            return word % size


def weights(distribution: Sequence[Fraction], denominator: int) -> tuple[int, ...]:
    """The integer weights of a distribution over a common denominator."""

    result = tuple(value * denominator for value in distribution)
    require(
        all(item.denominator == 1 for item in result),
        "the denominator must clear every probability",
    )
    return tuple(int(item) for item in result)


def pick(stream: Iterator[int], table: Sequence[int]) -> int:
    """Draw index i with probability table[i] / sum(table)."""

    point = uniform(stream, sum(table))
    for index, weight in enumerate(table):
        if point < weight:
            return index
        point -= weight
    raise AssertionError("a uniform point fell outside the table")


def capped_variance(k: int, alpha: Fraction) -> Fraction:
    """The variance of the tokens of one step under the capped geometric law."""

    law = [alpha**j * (1 - alpha) for j in range(k)] + [alpha**k]
    mean = sum((Fraction(j + 1) * law[j] for j in range(k + 1)), Fraction(0))
    square = sum((Fraction((j + 1) ** 2) * law[j] for j in range(k + 1)), Fraction(0))
    return square - mean * mean


def simulate_cell(
    spec: SimulationSpec, alpha: Fraction, draft_tokens: int
) -> dict[str, object]:
    """Run one cell of the grid and check it against the exact values."""

    require(type(spec) is SimulationSpec, "spec must be SimulationSpec")
    target = spec.target
    draft = spec.draft(alpha)
    denominator = lcm(*(value.denominator for value in (*target, *draft)))
    p_weights = weights(target, denominator)
    q_weights = weights(draft, denominator)
    rest = tuple(max(0, a - b) for a, b in zip(p_weights, q_weights))
    stream = words(f"cell:{decimal_text(alpha)}:{draft_tokens}", spec.seed)
    steps = spec.steps
    histogram = [0] * (draft_tokens + 1)
    first = [0] * len(target)
    emitted = checked = accepted = 0
    for _ in range(steps):
        kept = 0
        output = []
        for _ in range(draft_tokens):
            token = pick(stream, q_weights)
            checked += 1
            if uniform(stream, q_weights[token]) < min(
                p_weights[token], q_weights[token]
            ):
                kept += 1
                output.append(token)
                continue
            output.append(pick(stream, rest))
            break
        else:
            output.append(pick(stream, p_weights))
        accepted += kept
        histogram[kept] += 1
        for token in output:
            if emitted < steps:
                first[token] += 1
            emitted += 1
    expected = closed_form_tokens(draft_tokens, alpha)
    variance = capped_variance(draft_tokens, alpha)
    mean = Fraction(emitted, steps)
    mean_z = (mean - expected) ** 2 * steps / variance
    share = Fraction(accepted, checked)
    share_z = (share - alpha) ** 2 * checked / (alpha * (1 - alpha))
    bound = spec.z_bound**2
    token_z = Fraction(0)
    exact_tokens = True
    for count, chance in zip(first, target):
        if chance in (0, 1):
            exact_tokens = exact_tokens and count == chance * steps
            continue
        token_z = max(
            token_z,
            (Fraction(count, steps) - chance) ** 2 * steps / (chance * (1 - chance)),
        )
    return {
        "alpha": ratio_mapping(alpha),
        "draft_tokens": draft_tokens,
        "draft": [ratio_mapping(value) for value in draft],
        "steps": steps,
        "tokens": emitted,
        "tokens_histogram": histogram,
        "mean_tokens": ratio_mapping(mean),
        "expected_tokens": ratio_mapping(expected),
        "variance": ratio_mapping(variance),
        "mean_z_squared": ratio_mapping(mean_z),
        "mean_within_bound": mean_z <= bound,
        "checked_drafts": checked,
        "accepted_drafts": accepted,
        "acceptance": ratio_mapping(share),
        "acceptance_z_squared": ratio_mapping(share_z),
        "acceptance_within_bound": share_z <= bound,
        "first_token_counts": first,
        "token_z_squared_max": ratio_mapping(token_z),
        "tokens_within_bound": exact_tokens and token_z <= bound,
    }


def simulation_mapping(spec: SimulationSpec, grid: AcceptanceGrid) -> dict[str, object]:
    """Run every acceptance rate of the grid at every declared draft length."""

    require(type(grid) is AcceptanceGrid, "grid must be AcceptanceGrid")
    cells = [
        simulate_cell(spec, alpha, k)
        for alpha in grid.alphas
        for k in spec.draft_tokens
    ]
    return {
        "seed": spec.seed,
        "steps": spec.steps,
        "z_bound": spec.z_bound,
        "target": [ratio_mapping(value) for value in spec.target],
        "cells": cells,
    }
