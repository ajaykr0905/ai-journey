"""An exact proof that speculative sampling returns the target distribution.

Section 2.3 of Leviathan et al. 2023 gives the rule: draw x from the draft q,
keep it with probability min(1, p(x) / q(x)), and otherwise draw again from
the residual norm(max(0, p - q)). Appendix A.1 proves that the output follows
p for any p and q. This module checks that claim on small vocabularies with
exact fractions, so a check passes only on exact equality:

1. It enumerates every draft outcome x with q(x) > 0, and for a rejected x,
   every residual outcome y. Each path has the probability of its draws.
2. It sums the paths of each output token. The sum must equal p exactly.
3. The accepted mass of x is q(x) min(1, p(x) / q(x)) = min(p(x), q(x)), so
   the acceptance probability beta is sum(min(p, q)) (Theorem 3.5). It must
   also equal 1 - D_LK(p, q), with D_LK = sum(|p - q|) / 2 (Lemma 3.3).
4. The residual mass sum(max(0, p - q)) must equal 1 - beta, the normalizer
   that Appendix A.1 names.

When p equals q, the residual mass is zero. No draw is ever rejected, so the
residual is never used, and the module records it as absent.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .matmul_model_traffic import ratio_mapping
from .spec_theory_config import SamplingCase, require


def _vectors(p: Sequence[Fraction], q: Sequence[Fraction]) -> None:
    require(
        len(p) == len(q) >= 2
        and all(type(item) is Fraction and 0 <= item <= 1 for item in (*p, *q))
        and sum(p) == 1
        and sum(q) == 1,
        "p and q must be distributions of Fraction over one vocabulary",
    )


def overlap(p: Sequence[Fraction], q: Sequence[Fraction]) -> Fraction:
    """sum(min(p, q)): the acceptance probability of Theorem 3.5."""

    _vectors(p, q)
    return sum((min(a, b) for a, b in zip(p, q)), Fraction(0))


def residual(
    p: Sequence[Fraction], q: Sequence[Fraction]
) -> tuple[Fraction, ...] | None:
    """norm(max(0, p - q)), or None when p equals q and nothing is rejected."""

    _vectors(p, q)
    excess = [max(Fraction(0), a - b) for a, b in zip(p, q)]
    mass = sum(excess, Fraction(0))
    if mass == 0:
        return None
    return tuple(value / mass for value in excess)


def accept_probability(target: Fraction, draft: Fraction) -> Fraction:
    """min(1, p(x) / q(x)) for a draft token that q can draw."""

    require(
        type(target) is Fraction and type(draft) is Fraction and draft > 0,
        "the draft probability of a drawn token must be a positive Fraction",
    )
    return min(Fraction(1), target / draft)


@dataclass(frozen=True)
class Path:
    """One way through the rule: a draft token, the verdict, the output token."""

    draft: int
    accepted: bool
    output: int
    probability: Fraction


def enumerate_paths(p: Sequence[Fraction], q: Sequence[Fraction]) -> tuple[Path, ...]:
    """Every draft outcome and, after a rejection, every residual outcome."""

    _vectors(p, q)
    rest = residual(p, q)
    paths = []
    for token, drawn in enumerate(q):
        if drawn == 0:
            continue
        keep = accept_probability(p[token], drawn)
        if keep > 0:
            paths.append(Path(token, True, token, drawn * keep))
        if keep < 1:
            require(rest is not None, "a rejection needs a residual distribution")
            for output, chance in enumerate(rest):
                if chance > 0:
                    paths.append(
                        Path(token, False, output, drawn * (1 - keep) * chance)
                    )
    return tuple(paths)


def output_law(paths: Sequence[Path], size: int) -> tuple[Fraction, ...]:
    """The probability of each output token: the sum of its paths."""

    law = [Fraction(0)] * size
    for path in paths:
        law[path.output] += path.probability
    return tuple(law)


def proof_mapping(case: SamplingCase) -> dict[str, object]:
    """Enumerate one case and record each draft outcome and every check."""

    require(type(case) is SamplingCase, "case must be SamplingCase")
    p, q = case.p, case.q
    paths = enumerate_paths(p, q)
    law = output_law(paths, len(p))
    beta = overlap(p, q)
    distance = sum((abs(a - b) for a, b in zip(p, q)), Fraction(0)) / 2
    excess = sum((max(Fraction(0), a - b) for a, b in zip(p, q)), Fraction(0))
    rest = residual(p, q)
    draws = []
    for token, drawn in enumerate(q):
        keep = None if drawn == 0 else accept_probability(p[token], drawn)
        draws.append(
            {
                "token": token,
                "target": ratio_mapping(p[token]),
                "draft": ratio_mapping(drawn),
                "accept_probability": None if keep is None else ratio_mapping(keep),
                "accepted_mass": ratio_mapping(
                    Fraction(0) if keep is None else drawn * keep
                ),
                "rejected_mass": ratio_mapping(
                    Fraction(0) if keep is None else drawn * (1 - keep)
                ),
                "residual": None if rest is None else ratio_mapping(rest[token]),
                "output": ratio_mapping(law[token]),
            }
        )
    accepted = sum((path.probability for path in paths if path.accepted), Fraction(0))
    return {
        "name": case.name,
        "vocabulary": len(p),
        "paths": len(paths),
        "draws": draws,
        "acceptance": ratio_mapping(accepted),
        "overlap": ratio_mapping(beta),
        "lk_distance": ratio_mapping(distance),
        "residual_mass": ratio_mapping(excess),
        "residual_used": rest is not None,
        "draft_zero_where_target_positive": any(b == 0 < a for a, b in zip(p, q)),
        "target_zero_where_draft_positive": any(a == 0 < b for a, b in zip(p, q)),
        "output_equals_target": law == tuple(p),
        "acceptance_equals_overlap": accepted == beta,
        "overlap_equals_one_minus_distance": beta == 1 - distance,
        "residual_mass_equals_one_minus_acceptance": excess == 1 - beta,
    }


PROOF_CHECKS = (
    "output_equals_target",
    "acceptance_equals_overlap",
    "overlap_equals_one_minus_distance",
    "residual_mass_equals_one_minus_acceptance",
)


def proofs_mapping(cases: Sequence[SamplingCase]) -> list[dict[str, object]]:
    """Prove every declared case; the caller decides what a failure means."""

    return [proof_mapping(case) for case in cases]
