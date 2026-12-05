"""Tests of the exact acceptance model: Equation (1), Theorem 3.8 and the best k."""

from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import spec_theory_acceptance
from ai_journey.inference_speculative import SpeculativePlan
from ai_journey.spec_theory_acceptance import (
    SpecTheoryCheckError,
    acceptance_patterns,
    best_draft_tokens,
    break_even_alpha,
    closed_form_tokens,
    operations_factor,
    paper_mapping,
    table_1_checks,
    table_4_checks,
    tables_mapping,
    tokens_per_step,
    walltime_gain,
)
from ai_journey.spec_theory_config import SpecTheoryError, load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-88-spec-theory.json")
GRID = CONFIG.acceptance


def value(mapping):
    return Fraction(mapping["numerator"], mapping["denominator"])


def test_equation_1_and_the_day_61_sum_agree_exactly():
    for alpha in GRID.alphas:
        assert tokens_per_step(0, alpha) == 1
        for k in range(1, 13):
            expected = sum((alpha**i for i in range(k + 1)), Fraction(0))
            assert tokens_per_step(k, alpha) == expected
            assert closed_form_tokens(k, alpha) == expected
    assert tokens_per_step(4, Fraction(4, 5)) == Fraction(2101, 625)


def test_theorem_3_8_and_the_day_61_bound_agree_exactly():
    for alpha in GRID.alphas:
        for cost in GRID.draft_costs:
            for k in range(0, 13):
                assert walltime_gain(k, alpha, cost) == closed_form_tokens(k, alpha) / (
                    k * cost + 1
                )
    # Corollary 3.9: k = 1 gives (1 + alpha) / (1 + c).
    assert walltime_gain(1, Fraction(3, 4), Fraction(1, 10)) == Fraction(35, 22)


def test_theorem_3_8_holds_for_a_draft_slower_than_the_target():
    # Definition 3.7 puts no upper limit on c. With c > 1 no k pays, and the
    # Day 61 bound still agrees with the closed form.
    slow = Fraction(3, 2)

    assert walltime_gain(1, Fraction(4, 5), slow) == Fraction(18, 25)
    assert walltime_gain(4, Fraction(4, 5), slow) == Fraction(2101, 625) / 7
    best = best_draft_tokens(Fraction(4, 5), slow)
    assert (best.draft_tokens, best.gain, best.pays) == (0, 1, False)


def test_a_drifting_day_61_sum_is_caught(monkeypatch):
    monkeypatch.setattr(
        SpeculativePlan,
        "expected_output_tokens_per_target_pass",
        property(lambda plan: Fraction(1)),
    )

    with pytest.raises(SpecTheoryCheckError, match="Equation"):
        tokens_per_step(2, Fraction(1, 2))


def brute_force_best(alpha, cost):
    gains = [(walltime_gain(k, alpha, cost), -k) for k in range(0, 64)]
    gain, negative = max(gains)
    return -negative, gain


def test_the_best_k_matches_a_brute_force_search_and_corollary_3_9():
    for alpha in GRID.alphas:
        for cost in GRID.draft_costs:
            best = best_draft_tokens(alpha, cost)
            assert (best.draft_tokens, best.gain) == brute_force_best(alpha, cost)
            assert best.searched_up_to >= best.draft_tokens
            # No k past the search can beat the gain: E < 1 / (1 - alpha).
            bound = 1 / ((1 - alpha) * ((best.searched_up_to + 1) * cost + 1))
            assert bound <= best.gain
            if alpha > cost:
                assert best.gain >= (1 + alpha) / (1 + cost) > 1
    edge = best_draft_tokens(Fraction(1, 2), Fraction(1, 2))
    assert (edge.draft_tokens, edge.gain, edge.pays) == (0, 1, False)
    assert best_draft_tokens(Fraction(9, 10), Fraction(1, 20)).draft_tokens == 13
    assert best_draft_tokens(Fraction(4, 5), Fraction(1, 5)).draft_tokens == 4


def test_a_search_that_passes_the_guard_stops_with_an_error(monkeypatch):
    # The bound stops the search, but a guard still stops it at MAX_SEARCH.
    # At alpha 0.99 and c 0.01, the bound needs a k far past 8.
    monkeypatch.setattr(spec_theory_acceptance, "MAX_SEARCH", 8)

    with pytest.raises(SpecTheoryError, match="passed its cap"):
        best_draft_tokens(Fraction(99, 100), Fraction(1, 100))
    assert best_draft_tokens(Fraction(1, 2), Fraction(1, 10)).searched_up_to <= 8


def test_every_acceptance_pattern_sums_to_equation_1():
    example = acceptance_patterns(4, Fraction(4, 5))

    assert example["patterns"] == 16
    assert [value(item) for item in example["tokens_law"]] == [
        Fraction(1, 5),
        Fraction(4, 25),
        Fraction(16, 125),
        Fraction(64, 625),
        Fraction(256, 625),
    ]
    assert value(example["expected_tokens"]) == Fraction(2101, 625)
    for alpha in GRID.alphas:
        for k in GRID.draft_tokens:
            result = acceptance_patterns(k, alpha)
            assert result["matches_capped_geometric"] is True
            assert result["matches_equation_1"] is True
            assert sum(value(item) for item in result["tokens_law"]) == 1


def test_break_even_alpha_is_c_at_one_draft_and_grows_with_k():
    for cost in GRID.draft_costs:
        rows = [break_even_alpha(k, cost, 100) for k in GRID.break_even_draft_tokens]
        assert rows[0] == cost
        assert rows == sorted(rows)
        for k, alpha in zip(GRID.break_even_draft_tokens, rows):
            assert walltime_gain(k, alpha, cost) >= 1
            if alpha > Fraction(1, 100):
                assert walltime_gain(k, alpha - Fraction(1, 100), cost) < 1


def test_the_tables_cover_the_grid():
    tables = tables_mapping(GRID)

    assert len(tables["tokens"]) == len(GRID.alphas) == len(tables["gains"])
    assert [len(row["cells"]) for row in tables["gains"]] == [6] * 9
    assert len(tables["patterns"]) == 9 * 8
    cell = tables["gains"][-1]["cells"][0]
    assert cell["best_draft_tokens"] == 13
    assert cell["gain"]["decimal"] == "4.674134"
    assert cell["speculation_pays"] is True
    assert tables["break_even"][0]["break_even_alpha"][0]["decimal"] == "0.050000"


def test_table_1_reproduces_at_two_decimals():
    rows = table_1_checks(CONFIG.table("table_1"))

    assert len(rows) == 6
    assert all(row["operations_within_rounding"] for row in rows)
    assert all(row["speed_within_rounding"] for row in rows)
    assert rows[5]["speed_model"]["decimal"] == "6.861894"
    assert operations_factor(2, Fraction(3, 5), Fraction(0)) == Fraction(75, 49)


def test_table_4_reproduces_within_the_rounding_of_alpha_and_c():
    rows = table_4_checks(CONFIG.table("table_4"))
    misses = [
        (row["task"], row["draft"], row["temperature"])
        for row in rows
        if not row["expected_within_rounding"]
    ]

    # The printed alpha and c give 9 of the 12 printed EXP values. The other
    # three lie in the range that the rounding of alpha and c allows.
    assert misses == [
        ("ENDE", "T5-BASE", 1),
        ("ENDE", "T5-LARGE", 1),
        ("CNNDM", "T5-LARGE", 1),
    ]
    assert all(row["range_within_rounding"] for row in rows)
    assert rows[0]["expected_model"]["decimal"] == "3.157499"
    assert paper_mapping({t.key: t for t in CONFIG.tables})["table_4"]["rows"] == rows


@pytest.mark.parametrize(
    ("call", "message"),
    (
        (lambda: tokens_per_step(1, Fraction(1)), "alpha"),
        (lambda: tokens_per_step(1, Fraction(0)), "alpha"),
        (lambda: tokens_per_step(True, Fraction(1, 2)), "draft tokens"),
        (lambda: walltime_gain(1, Fraction(1, 2), Fraction(0)), "c must"),
        (lambda: walltime_gain(1, 0.5, Fraction(1, 2)), "alpha"),
        (lambda: acceptance_patterns(13, Fraction(1, 2)), "pattern draft tokens"),
        (lambda: operations_factor(1, Fraction(1, 2), Fraction(-1)), "c_hat"),
    ),
)
def test_bad_inputs_are_refused(call, message):
    with pytest.raises(SpecTheoryError, match=message):
        call()
