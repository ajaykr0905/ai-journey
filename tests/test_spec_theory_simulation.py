"""Tests of the seeded exact draws of Algorithm 1 against Equation (1)."""

from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest

from ai_journey.spec_theory_acceptance import acceptance_patterns
from ai_journey.spec_theory_config import SimulationSpec, SpecTheoryError, load_config
from ai_journey.spec_theory_simulation import (
    capped_variance,
    pick,
    simulate_cell,
    simulation_mapping,
    uniform,
    weights,
    words,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-88-spec-theory.json")
SPEC = CONFIG.simulation


def value(mapping):
    return Fraction(mapping["numerator"], mapping["denominator"])


@pytest.fixture(scope="module")
def simulation():
    return simulation_mapping(SPEC, CONFIG.acceptance)


def test_the_stream_is_sha256_counter_blocks():
    stream = words("x", 1)
    block = sha256(b"ai-journey-spec-theory:x:1:0").digest()

    assert [next(stream) for _ in range(8)] == [
        int.from_bytes(block[start : start + 4], "big") for start in range(0, 32, 4)
    ]
    second = sha256(b"ai-journey-spec-theory:x:1:1").digest()
    assert next(stream) == int.from_bytes(second[:4], "big")


def test_uniform_and_pick_are_exact():
    # 2**32 - 1 lies in the top partial range of size 3, so it is redrawn.
    assert uniform(iter([2**32 - 1, 5]), 3) == 2
    assert uniform(iter([7]), 1) == 0
    table = (0, 3, 1)
    assert [pick(iter([point]), table) for point in range(4)] == [1, 1, 1, 2]
    assert weights((Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)), 8) == (4, 2, 2)
    with pytest.raises(SpecTheoryError, match="clear"):
        weights((Fraction(1, 3), Fraction(2, 3)), 8)
    with pytest.raises(SpecTheoryError, match="size"):
        uniform(iter([1]), 0)


def test_the_capped_variance_matches_the_pattern_law():
    for alpha in CONFIG.acceptance.alphas:
        for k in (1, 2, 4, 8):
            law = [value(item) for item in acceptance_patterns(k, alpha)["tokens_law"]]
            mean = sum(Fraction(j + 1) * law[j] for j in range(k + 1))
            square = sum(Fraction((j + 1) ** 2) * law[j] for j in range(k + 1))
            assert capped_variance(k, alpha) == square - mean * mean


def test_every_cell_agrees_with_equation_1_at_the_declared_bound(simulation):
    cells = simulation["cells"]

    assert len(cells) == 9 * 3
    assert simulation["z_bound"] == 5 and simulation["steps"] == 2000
    for cell in cells:
        assert cell["mean_within_bound"] is True
        assert cell["acceptance_within_bound"] is True
        assert cell["tokens_within_bound"] is True
        assert sum(cell["tokens_histogram"]) == cell["steps"]
        assert sum(cell["first_token_counts"]) == cell["steps"]
        assert cell["tokens"] == sum(
            (index + 1) * count for index, count in enumerate(cell["tokens_histogram"])
        )
        assert value(cell["mean_tokens"]) == Fraction(cell["tokens"], cell["steps"])
        assert cell["accepted_drafts"] <= cell["checked_drafts"]
        assert sum(value(item) for item in cell["draft"]) == 1


def test_the_draws_are_deterministic(simulation):
    assert simulation_mapping(SPEC, CONFIG.acceptance) == simulation


def test_a_draft_with_another_overlap_fails_the_mean_check(monkeypatch):
    honest = SimulationSpec.draft
    monkeypatch.setattr(
        SimulationSpec,
        "draft",
        lambda spec, alpha: honest(spec, alpha - Fraction(1, 10)),
    )
    cell = simulate_cell(SPEC, Fraction(4, 5), 8)

    assert cell["mean_within_bound"] is False
    assert cell["acceptance_within_bound"] is False
    assert value(cell["mean_z_squared"]) > 25


def test_simulate_cell_refuses_a_bad_spec():
    with pytest.raises(SpecTheoryError, match="SimulationSpec"):
        simulate_cell({"seed": 1}, Fraction(1, 2), 2)
    with pytest.raises(SpecTheoryError, match="needs more probability"):
        simulate_cell(SPEC, Fraction(1, 4), 2)
