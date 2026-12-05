"""A declared hourly price over measured tokens per hour, in exact arithmetic."""

from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.serve_load_config import ServeLoadError, load_config
from ai_journey.serve_load_cost import cost_rows, tokens_per_hour, usd_per_million

ROOT = Path(__file__).resolve().parents[1]


def test_one_thousand_tokens_a_second_cost_the_price_over_3_6():
    # 1000 tokens in 1 s is 3.6 million tokens in one hour.
    assert tokens_per_hour(1000, 10**9) == 3_600_000.0
    assert usd_per_million(Fraction("3.673"), 1000, 10**9) == float(
        Fraction(3673, 3600)
    )


def test_the_cost_rounds_once_from_exact_fractions():
    price, tokens, wall = Fraction("0.562"), 1976, 712_345_679

    exact = price * wall * 10**6 / (tokens * 3600 * 10**9)

    assert usd_per_million(price, tokens, wall) == float(exact)
    assert usd_per_million(price, tokens, 2 * wall) == float(2 * exact)


@pytest.mark.parametrize(
    ("price", "tokens", "wall"),
    [
        (3.673, 10, 10),
        (Fraction(0), 10, 10),
        (Fraction(1), 0, 10),
        (Fraction(1), 10, 0),
        (Fraction(1), True, 10),
        (Fraction(1), 10, 1.5),
    ],
)
def test_the_cost_refuses_inputs_that_are_not_exact_and_positive(price, tokens, wall):
    with pytest.raises(ServeLoadError):
        usd_per_million(price, tokens, wall)


def test_each_declared_price_prices_each_side():
    config = load_config(ROOT / "config/day-87-serve-load.json")
    wall = {"p25_ns": 9 * 10**8, "median_ns": 10**9, "p75_ns": 12 * 10**8}
    sides = [
        {
            "side": "cpu-batch-1",
            "device": "cpu",
            "batch_size": 1,
            "output_tokens": 1000,
            "wall": wall,
        },
        {
            "side": "mps-batch-16",
            "device": "mps",
            "batch_size": 16,
            "output_tokens": 2000,
            "wall": wall,
        },
    ]

    rows = cost_rows(config, sides)

    assert [(row["price"], row["side"]) for row in rows] == [
        ("azure-nc24ads-a100-v4", "cpu-batch-1"),
        ("azure-nc24ads-a100-v4", "mps-batch-16"),
        ("azure-d16ps-v6", "cpu-batch-1"),
        ("azure-d16ps-v6", "mps-batch-16"),
    ]
    first = rows[0]
    assert first["usd_per_hour"] == "3.673"
    assert first["output_tokens_per_hour"] == 3_600_000.0
    assert first["usd_per_million_output_tokens"] == float(Fraction(3673, 3600))
    low, high = first["usd_per_million_output_tokens_range"]
    assert low < first["usd_per_million_output_tokens"] < high
    assert rows[3]["usd_per_million_output_tokens"] == float(Fraction(562, 7200))
