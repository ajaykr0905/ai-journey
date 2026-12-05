"""The acceptance model of Leviathan et al. 2023 in exact fractions.

Each formula is a declared input of ``config/day-88-spec-theory.json`` with
its section of the paper (arXiv:2211.17192v2). For k draft tokens, an
acceptance rate alpha and a draft cost ratio c:

- Section 3.1, Equation (1): one run of Algorithm 1 gives
  E(k, alpha) = (1 - alpha**(k + 1)) / (1 - alpha) tokens on average, when
  the acceptances are i.i.d. with mean alpha. The count is a capped
  geometric variable: P(T = j + 1) = alpha**j (1 - alpha) for j < k, and
  P(T = k + 1) = alpha**k;
- Section 3.3, Theorem 3.8: the walltime improvement is
  S(k, alpha, c) = E(k, alpha) / (k c + 1). The proof assumes that a target
  run on k + 1 tokens takes the time of a run on one token;
- Section 3.3, Corollary 3.9: alpha > c gives S(1) = (1 + alpha) / (1 + c) > 1;
- Section 3.4, Theorem 3.11: the operations grow by
  (1 - alpha)(k c_hat + k + 1) / (1 - alpha**(k + 1));
- Section 3.5: the best k is the integer that maximizes S.

The Day 61 ``inference_speculative.SpeculativePlan`` already sums
1 + alpha + ... + alpha**k and divides by 1 + k c. This module calls it for
every value and checks it against the closed forms above, so the two codes
must agree exactly. k = 0 is plain decoding: E = 1 and S = 1.

The best k needs no fixed list of k. E(k, alpha) < 1 / (1 - alpha) for every
k, so S(k) < 1 / ((1 - alpha)(k c + 1)). The search stops at the first k
where that bound is at most the best gain so far: no larger k can do better.
A guard still raises ``SpecTheoryError`` when the search passes
k = MAX_SEARCH = 4096. A grid near alpha = 1 with a small c can reach it: at
alpha = 0.999999 and c = 0.001, the best k is above 40000. The exact
fractions grow with k, so such a search is also slow.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from .inference_speculative import SpeculativePlan
from .matmul_model_traffic import ratio_mapping
from .spec_theory_config import (
    MAX_DRAFT_TOKENS,
    AcceptanceGrid,
    PaperTable,
    SpecTheoryError,
    printed,
    require,
)

MAX_SEARCH = 4096
MAX_PATTERN_TOKENS = MAX_DRAFT_TOKENS


class SpecTheoryCheckError(SpecTheoryError):
    """Raised when two codes of one formula, or a proof or a draw, disagree."""


def _rate(alpha: object, name: str = "alpha") -> Fraction:
    require(
        type(alpha) is Fraction and 0 < alpha < 1,
        f"{name} must be a Fraction in (0, 1)",
    )
    return alpha


def _draft_tokens(value: object, low: int = 1) -> int:
    require(
        type(value) is int and low <= value <= MAX_SEARCH,
        f"draft tokens must be an integer in [{low}, {MAX_SEARCH}]",
    )
    return value


def _plan(k: int, alpha: Fraction) -> SpeculativePlan:
    return SpeculativePlan(k, alpha.numerator, alpha.denominator)


def closed_form_tokens(k: int, alpha: Fraction) -> Fraction:
    """Equation (1) as the paper writes it."""

    _draft_tokens(k, 0)
    alpha = _rate(alpha)
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def tokens_per_step(k: int, alpha: Fraction) -> Fraction:
    """E(k, alpha) from the Day 61 plan, checked against Equation (1)."""

    _draft_tokens(k, 0)
    alpha = _rate(alpha)
    value = (
        Fraction(1)
        if k == 0
        else _plan(k, alpha).expected_output_tokens_per_target_pass
    )
    if value != closed_form_tokens(k, alpha):
        raise SpecTheoryCheckError(f"the Day 61 sum differs from Equation (1) at k={k}")
    return value


def walltime_gain(k: int, alpha: Fraction, cost: Fraction) -> Fraction:
    """S(k, alpha, c) from the Day 61 plan, checked against Theorem 3.8.

    Definition 3.7 puts no upper limit on c: a draft can be slower than the
    target, and then c > 1 and no k pays.
    """

    _draft_tokens(k, 0)
    alpha = _rate(alpha)
    require(type(cost) is Fraction and cost > 0, "c must be a positive Fraction")
    closed = closed_form_tokens(k, alpha) / (k * cost + 1)
    if k == 0:
        return closed
    value = _plan(k, alpha).expected_speedup_bound(
        draft_cost_numerator=cost.numerator, draft_cost_denominator=cost.denominator
    )
    if value != closed:
        raise SpecTheoryCheckError(
            f"the Day 61 bound differs from Theorem 3.8 at k={k}"
        )
    return value


def operations_factor(k: int, alpha: Fraction, cost_hat: Fraction) -> Fraction:
    """Theorem 3.11: the factor of extra arithmetic for c_hat >= 0."""

    _draft_tokens(k, 1)
    alpha = _rate(alpha)
    require(type(cost_hat) is Fraction and cost_hat >= 0, "c_hat must be >= 0")
    return (1 - alpha) * (k * cost_hat + k + 1) / (1 - alpha ** (k + 1))


@dataclass(frozen=True)
class BestDraft:
    """The best k of Section 3.5 and where the search could stop."""

    alpha: Fraction
    cost: Fraction
    draft_tokens: int
    gain: Fraction
    searched_up_to: int

    @property
    def pays(self) -> bool:
        return self.draft_tokens > 0

    def to_mapping(self) -> dict[str, object]:
        return {
            "draft_cost": ratio_mapping(self.cost),
            "best_draft_tokens": self.draft_tokens,
            "gain": ratio_mapping(self.gain),
            "searched_up_to": self.searched_up_to,
            "speculation_pays": self.pays,
            "corollary_3_9_gain": ratio_mapping((1 + self.alpha) / (1 + self.cost)),
        }


def best_draft_tokens(alpha: Fraction, cost: Fraction) -> BestDraft:
    """Return the smallest k with the largest S, with k = 0 for plain decoding."""

    alpha = _rate(alpha)
    best_k, best = 0, walltime_gain(0, alpha, cost)
    k = 0
    while True:
        bound = 1 / ((1 - alpha) * ((k + 1) * cost + 1))
        if bound <= best:
            return BestDraft(alpha, cost, best_k, best, k)
        k += 1
        if k > MAX_SEARCH:
            raise SpecTheoryError("the best k search passed its cap")
        gain = walltime_gain(k, alpha, cost)
        if gain > best:
            best_k, best = k, gain


def acceptance_patterns(k: int, alpha: Fraction) -> dict[str, object]:
    """Enumerate all 2**k accept or reject outcomes of k i.i.d. draft checks.

    A step keeps the leading accepted drafts and one more token, so it gives
    n + 1 tokens for n leading accepts. The exact sum must equal Equation (1)
    and the capped geometric law of Section 3.1.
    """

    require(
        type(k) is int and 1 <= k <= MAX_PATTERN_TOKENS,
        f"pattern draft tokens must be an integer in [1, {MAX_PATTERN_TOKENS}]",
    )
    alpha = _rate(alpha)
    law = [Fraction(0)] * (k + 1)
    for pattern in range(1 << k):
        probability = Fraction(1)
        leading = 0
        open_run = True
        for position in range(k):
            accepted = bool(pattern >> position & 1)
            probability *= alpha if accepted else 1 - alpha
            if open_run and accepted:
                leading += 1
            else:
                open_run = False
        law[leading] += probability
    geometric = [alpha**j * (1 - alpha) for j in range(k)] + [alpha**k]
    expected = sum((Fraction(j + 1) * law[j] for j in range(k + 1)), Fraction(0))
    return {
        "alpha": ratio_mapping(alpha),
        "draft_tokens": k,
        "patterns": 1 << k,
        "tokens_law": [ratio_mapping(value) for value in law],
        "expected_tokens": ratio_mapping(expected),
        "matches_capped_geometric": law == geometric,
        "matches_equation_1": expected == closed_form_tokens(k, alpha),
    }


def break_even_alpha(k: int, cost: Fraction, denominator: int) -> Fraction:
    """The smallest alpha = i / denominator with S(k, alpha, c) >= 1 (Day 61 code)."""

    _draft_tokens(k, 1)
    require(type(cost) is Fraction and 0 < cost <= 1, "c must be a Fraction in (0, 1]")
    found = SpeculativePlan(
        k, denominator, denominator
    ).minimum_acceptance_for_break_even(
        draft_cost_numerator=cost.numerator, draft_cost_denominator=cost.denominator
    )
    if found is None:
        raise SpecTheoryError(f"no alpha on the grid breaks even at k={k}")
    return found


def tables_mapping(grid: AcceptanceGrid) -> dict[str, object]:
    """Return the token, gain, break-even and pattern tables of the grid."""

    require(type(grid) is AcceptanceGrid, "grid must be AcceptanceGrid")
    tokens = [
        {
            "alpha": ratio_mapping(alpha),
            "tokens_per_step": [
                ratio_mapping(tokens_per_step(k, alpha)) for k in grid.draft_tokens
            ],
        }
        for alpha in grid.alphas
    ]
    gains = [
        {
            "alpha": ratio_mapping(alpha),
            "cells": [
                best_draft_tokens(alpha, cost).to_mapping() for cost in grid.draft_costs
            ],
        }
        for alpha in grid.alphas
    ]
    even = [
        {
            "draft_cost": ratio_mapping(cost),
            "break_even_alpha": [
                ratio_mapping(break_even_alpha(k, cost, grid.break_even_denominator))
                for k in grid.break_even_draft_tokens
            ],
        }
        for cost in grid.draft_costs
    ]
    patterns = [
        acceptance_patterns(k, alpha)
        for alpha in grid.alphas
        for k in grid.draft_tokens
    ]
    return {
        "draft_tokens": list(grid.draft_tokens),
        "break_even_draft_tokens": list(grid.break_even_draft_tokens),
        "break_even_denominator": grid.break_even_denominator,
        "tokens": tokens,
        "gains": gains,
        "break_even": even,
        "patterns": patterns,
    }


def _half_unit(places: int) -> Fraction:
    return Fraction(5, 10 ** (places + 1))


def _within(value: Fraction, shown: Fraction, places: int) -> bool:
    return abs(value - shown) <= _half_unit(places)


def table_1_checks(table: PaperTable) -> list[dict[str, object]]:
    """Recompute each Table 1 row at c = c_hat = 0 and compare at its rounding."""

    require(type(table) is PaperTable and table.key == "table_1", "need Table 1")
    rows = []
    for row in table.rows:
        alpha, _ = printed(row.alpha, "alpha")
        operations = operations_factor(row.gamma, alpha, Fraction(0))
        speed = tokens_per_step(row.gamma, alpha)
        shown_ops, ops_places = printed(row.operations, "operations")
        shown_speed, speed_places = printed(row.speed, "speed")
        rows.append(
            {
                **row.to_mapping(),
                "operations_model": ratio_mapping(operations),
                "speed_model": ratio_mapping(speed),
                "operations_within_rounding": _within(
                    operations, shown_ops, ops_places
                ),
                "speed_within_rounding": _within(speed, shown_speed, speed_places),
            }
        )
    return rows


def table_4_checks(table: PaperTable) -> list[dict[str, object]]:
    """Recompute each Table 4 EXP with Theorem 3.8 and compare at its rounding.

    The paper prints alpha and c rounded. ``range`` gives the gains that the
    rounding of alpha and c allows: S grows with alpha and falls with c.
    """

    require(type(table) is PaperTable and table.key == "table_4", "need Table 4")
    rows = []
    for row in table.rows:
        alpha, alpha_places = printed(row.alpha, "alpha")
        cost, cost_places = printed(row.c, "c")
        shown, places = printed(row.expected, "expected")
        point = walltime_gain(row.gamma, alpha, cost)
        low = walltime_gain(
            row.gamma,
            alpha - _half_unit(alpha_places),
            cost + _half_unit(cost_places),
        )
        high = walltime_gain(
            row.gamma,
            alpha + _half_unit(alpha_places),
            cost - _half_unit(cost_places),
        )
        half = _half_unit(places)
        rows.append(
            {
                **row.to_mapping(),
                "expected_model": ratio_mapping(point),
                "expected_within_rounding": _within(point, shown, places),
                "range_low": ratio_mapping(low),
                "range_high": ratio_mapping(high),
                "range_within_rounding": low <= shown + half and high >= shown - half,
            }
        )
    return rows


def paper_mapping(tables: Mapping[str, PaperTable]) -> dict[str, object]:
    """Return both paper checks with the section and caption of each table."""

    result = {}
    for key, check in (("table_1", table_1_checks), ("table_4", table_4_checks)):
        table = tables[key]
        result[key] = {
            "source": table.source,
            "section": table.section,
            "label": table.label,
            "rows": check(table),
        }
    return result
