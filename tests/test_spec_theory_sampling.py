"""Tests of the exact enumeration proof of speculative sampling."""

import random
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import spec_theory_sampling
from ai_journey.spec_theory_config import SamplingCase, SpecTheoryError, load_config
from ai_journey.spec_theory_sampling import (
    PROOF_CHECKS,
    accept_probability,
    enumerate_paths,
    output_law,
    overlap,
    proof_mapping,
    proofs_mapping,
    residual,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-88-spec-theory.json")
CASES = {case.name: case for case in CONFIG.cases}


def value(mapping):
    return Fraction(mapping["numerator"], mapping["denominator"])


def test_every_declared_case_returns_the_target_exactly():
    proofs = proofs_mapping(CONFIG.cases)

    assert [proof["name"] for proof in proofs] == list(CASES)
    for proof in proofs:
        assert all(proof[check] is True for check in PROOF_CHECKS), proof["name"]
    assert [value(proof["acceptance"]) for proof in proofs] == [
        Fraction(3, 4),
        Fraction(1, 2),
        Fraction(2, 3),
        Fraction(0),
        Fraction(1),
        Fraction(3, 5),
        Fraction(1, 4),
        Fraction(2, 3),
    ]


def test_the_worked_example_step_by_step():
    proof = proof_mapping(CASES["uniform-draft"])
    draws = proof["draws"]

    assert [value(item["accept_probability"]) for item in draws] == [
        1,
        1,
        Fraction(1, 2),
        Fraction(1, 2),
    ]
    assert [value(item["accepted_mass"]) for item in draws] == [
        Fraction(1, 4),
        Fraction(1, 4),
        Fraction(1, 8),
        Fraction(1, 8),
    ]
    assert [value(item["rejected_mass"]) for item in draws] == [
        0,
        0,
        Fraction(1, 8),
        Fraction(1, 8),
    ]
    assert [value(item["residual"]) for item in draws] == [1, 0, 0, 0]
    assert [value(item["output"]) for item in draws] == list(CASES["uniform-draft"].p)
    assert value(proof["residual_mass"]) == Fraction(1, 4)
    assert proof["paths"] == 6


def test_a_token_the_draft_never_draws_comes_from_the_residual_alone():
    case = CASES["draft-misses-a-token"]
    proof = proof_mapping(case)

    assert proof["draft_zero_where_target_positive"] is True
    assert proof["draws"][0]["accept_probability"] is None
    assert value(proof["draws"][0]["accepted_mass"]) == 0
    assert residual(case.p, case.q) == (1, 0, 0, 0)
    assert value(proof["draws"][0]["output"]) == Fraction(1, 2)
    assert all(
        path.output == 0
        for path in enumerate_paths(case.p, case.q)
        if not path.accepted
    )


def test_the_edge_cases_keep_their_shape():
    disjoint = proof_mapping(CASES["disjoint-support"])
    assert value(disjoint["acceptance"]) == 0 and disjoint["output_equals_target"]
    assert value(disjoint["lk_distance"]) == 1

    same = proof_mapping(CASES["identical"])
    assert same["residual_used"] is False and same["paths"] == 3
    assert all(item["residual"] is None for item in same["draws"])

    banned = proof_mapping(CASES["draft-proposes-a-banned-token"])
    assert banned["target_zero_where_draft_positive"] is True
    assert value(banned["draws"][0]["accept_probability"]) == 0

    greedy = CASES["greedy-target"]
    assert overlap(greedy.p, greedy.q) == greedy.q[1]


def test_a_wrong_residual_breaks_the_proof(monkeypatch):
    # Draw again from p itself, a common mistake: token 0 then gets too little.
    monkeypatch.setattr(spec_theory_sampling, "residual", lambda p, q: tuple(p))
    proof = proof_mapping(CASES["uniform-draft"])

    assert proof["output_equals_target"] is False
    assert value(proof["draws"][0]["output"]) == Fraction(1, 4) + Fraction(1, 8)
    assert value(proof["draws"][2]["output"]) == Fraction(5, 32)


def random_distribution(rng, size):
    weights = [rng.choice((0, 0, 1, 2, 3, 5, 8)) for _ in range(size)]
    if sum(weights) == 0:
        weights[rng.randrange(size)] = 1
    total = sum(weights)
    return tuple(Fraction(weight, total) for weight in weights)


def test_any_pair_of_small_distributions_returns_the_target():
    rng = random.Random(88)
    for _ in range(300):
        size = rng.randrange(2, 7)
        p, q = random_distribution(rng, size), random_distribution(rng, size)
        paths = enumerate_paths(p, q)
        assert output_law(paths, size) == p
        accepted = sum((path.probability for path in paths if path.accepted), 0)
        assert accepted == sum(min(a, b) for a, b in zip(p, q))


def test_bad_inputs_are_refused():
    with pytest.raises(SpecTheoryError, match="distributions"):
        overlap((Fraction(1, 2), Fraction(1, 3)), (Fraction(1, 2), Fraction(1, 2)))
    with pytest.raises(SpecTheoryError, match="distributions"):
        residual((Fraction(1),), (Fraction(1),))
    with pytest.raises(SpecTheoryError, match="positive"):
        accept_probability(Fraction(1, 2), Fraction(0))
    with pytest.raises(SpecTheoryError, match="SamplingCase"):
        proof_mapping({"name": "x"})
    with pytest.raises(SpecTheoryError, match="one vocabulary"):
        third = Fraction(1, 3)
        SamplingCase("x", (Fraction(1, 2),) * 2, (third,) * 3)
