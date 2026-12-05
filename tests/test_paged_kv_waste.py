"""Tests of the reserved, internal and external waste rules and the batch capacity."""

import random
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.paged_kv_blocks import PagedKVError
from ai_journey.paged_kv_config import load_config
from ai_journey.paged_kv_waste import (
    CONTIGUOUS,
    PAGED,
    SHARES,
    Scheme,
    capacity,
    contiguous_point,
    derivation,
    figure_3,
    paged_point,
    schemes,
    waste_table,
)
from ai_journey.paged_kv_workload import LengthSet, RequestShape, length_sets

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-86-paged-kv.json")
BUDGET = CONFIG.kv_budget_bytes
PER_TOKEN = CONFIG.kv_bytes_per_token


def fraction(mapping):
    return Fraction(mapping["numerator"], mapping["denominator"])


def test_figure_3_counts_come_out_of_the_contiguous_rule():
    assert figure_3() == [
        {
            "request": "A",
            "prompt_tokens": 7,
            "output_tokens": 3,
            "generated_tokens": 1,
            "chunk_tokens": 2048,
            "used": 8,
            "reserved": 2,
            "internal": 2038,
            "allocated": 2048,
        },
        {
            "request": "B",
            "prompt_tokens": 3,
            "output_tokens": 2,
            "generated_tokens": 1,
            "chunk_tokens": 512,
            "used": 4,
            "reserved": 1,
            "internal": 507,
            "allocated": 512,
        },
    ]


def test_a_paged_request_splits_its_last_block_into_reserved_and_internal():
    # p = 7, o = 3, B = 4: the points hold 7, 8, 9 and 10 tokens.
    points = [paged_point(7, 3, g, 4) for g in range(4)]

    assert [(item.used, item.reserved, item.internal) for item in points] == [
        (7, 1, 0),
        (8, 0, 0),
        (9, 1, 2),
        (10, 0, 2),
    ]
    assert Scheme(PAGED, 4).lifetime(RequestShape(7, 3)) == (
        Fraction(17, 2),
        Fraction(1, 2),
        Fraction(1),
    )
    assert Scheme(CONTIGUOUS, 16).lifetime(RequestShape(7, 3)) == (
        Fraction(17, 2),
        Fraction(3, 2),
        Fraction(6),
    )


@pytest.mark.parametrize("seed", range(8))
def test_the_rules_partition_every_allocation(seed):
    rng = random.Random(seed)
    for _ in range(300):
        prompt, output = rng.randint(1, 300), rng.randint(1, 300)
        generated = rng.randint(0, output)
        size = rng.choice((1, 2, 3, 8, 16, 32, 64))
        page = paged_point(prompt, output, generated, size)
        chunk = contiguous_point(prompt, output, generated, 1024)
        assert page.used == chunk.used == prompt + generated
        assert page.allocated % size == 0 and page.allocated >= page.used
        assert page.reserved + page.internal < size
        assert chunk.reserved == output - generated
        assert chunk.allocated == 1024
        # Paging never wastes more than the chunk of the same request.
        assert page.allocated <= chunk.allocated or prompt + output > 1024


def closed_form(shape, size):
    """Sum the paged slots over all decode points without visiting each point."""

    p, f = shape.prompt_tokens, shape.final_tokens
    points = shape.output_tokens + 1

    def ceil_sum(x):
        q, r = divmod(x, size)
        return size * q * (q + 1) // 2 + r * (q + 1)

    allocated = size * (ceil_sum(f) - ceil_sum(p - 1))
    # The sum of the integers p to f is a whole number.
    used = (p + f) * points // 2
    last = -(-f // size)
    tail = last * size - f
    # Only the points inside the last final block see its never-filled tail.
    internal = (f - max(p, (last - 1) * size + 1) + 1) * tail
    reserved = allocated - used - internal
    return (
        Fraction(used, points),
        Fraction(reserved, points),
        Fraction(internal, points),
    )


@pytest.mark.parametrize("size", [1, 3, 8, 16, 32])
def test_the_lifetime_average_matches_a_closed_form(size):
    rng = random.Random(size)
    for _ in range(200):
        shape = RequestShape(rng.randint(1, 200), rng.randint(1, 200))
        assert Scheme(PAGED, size).lifetime(shape) == closed_form(shape, size)


def rows():
    return {(row["set"], row["scheme"]): row for row in waste_table(CONFIG)}


def test_the_batches_follow_from_the_units_of_the_budget():
    table = rows()
    units = {item["scheme"]: item["units"] for item in derivation(CONFIG)["units"]}

    assert units == {
        "contiguous-2048": 7,
        "paged-8": 1966,
        "paged-16": 983,
        "paged-32": 491,
    }
    for key in (
        "sharegpt-mean",
        "sharegpt-synthetic",
        "alpaca-mean",
        "alpaca-synthetic",
    ):
        assert table[(key, "contiguous-2048")]["batch"] == 7
    # Mean requests need ceil(499 / B) or ceil(77 / B) blocks each.
    assert table[("sharegpt-mean", "paged-8")]["batch"] == 1966 // 63 == 31
    assert table[("sharegpt-mean", "paged-16")]["batch"] == 983 // 32 == 30
    assert table[("sharegpt-mean", "paged-32")]["batch"] == 491 // 16 == 30
    assert table[("alpaca-mean", "paged-8")]["batch"] == 1966 // 10 == 196
    assert table[("alpaca-mean", "paged-16")]["batch"] == 983 // 5 == 196
    assert table[("alpaca-mean", "paged-32")]["batch"] == 491 // 3 == 163
    assert {row["limited_by"] for row in table.values()} == {"memory"}


def test_every_row_splits_the_whole_budget():
    for row in waste_table(CONFIG):
        assert sum(fraction(row["shares"][name]) for name in SHARES) == 1
        total = sum(fraction(row["average_bytes"][name]) for name in SHARES)
        assert total == BUDGET
        assert fraction(row["average_bytes"]["external"]) == BUDGET % row["unit_bytes"]
        assert row["final"]["allocated_bytes"] <= BUDGET
        if row["kind"] == CONTIGUOUS:
            assert fraction(row["average_bytes"]["free"]) == 0


def test_the_final_point_matches_the_day_61_paging_helper():
    for lengths in length_sets(CONFIG):
        for scheme in schemes(CONFIG):
            fit = capacity(lengths, scheme, BUDGET, PER_TOKEN)
            points = [
                scheme.point(shape, shape.output_tokens)
                for shape in lengths.shapes[: fit.batch]
            ]
            assert sum(item.reserved for item in points) == 0
            assert sum(item.internal for item in points) == fit.final_internal_tokens
            assert sum(item.allocated for item in points) * PER_TOKEN == (
                fit.final_allocated_bytes
            )


def test_the_derivation_steps_multiply_to_the_declared_numbers():
    steps = derivation(CONFIG)
    token = steps["kv_bytes_per_token"]

    assert (
        token["keys_and_values"]
        * token["layers"]
        * token["attention_heads"]
        * token["head_dim"]
        * token["bytes_per_element"]
        == token["bytes"]
        == 819_200
    )
    assert token["kib"]["decimal"] == "800.000000"
    assert steps["max_request"]["gib"]["decimal"] == "1.562500"
    assert steps["budget"]["slots"] == 15_728
    assert steps["budget"]["slot_tail_bytes"] == BUDGET - 15_728 * 819_200 == 524_288


def test_a_short_length_set_is_limited_by_its_requests():
    lengths = LengthSet("tiny", "alpaca", "mean", (RequestShape(19, 58),) * 3)
    fit = capacity(lengths, Scheme(PAGED, 16), BUDGET, PER_TOKEN)

    assert (fit.batch, fit.limited_by) == (3, "requests")


def test_bad_inputs_are_refused():
    long = LengthSet("long", "sharegpt", "mean", (RequestShape(2000, 100),))
    with pytest.raises(PagedKVError, match="exceeds the chunk"):
        capacity(long, Scheme(CONTIGUOUS, 2048), BUDGET, PER_TOKEN)
    with pytest.raises(PagedKVError, match="no request"):
        capacity(long, Scheme(PAGED, 16), 1000, PER_TOKEN)
    for call in (
        lambda: Scheme("buddy", 16),
        lambda: Scheme(PAGED, 0),
        lambda: contiguous_point(7, 3, 4, 2048),
        lambda: contiguous_point(7, 3, 1, 9),
        lambda: paged_point(0, 3, 0, 4),
        lambda: paged_point(7, 3, 0, 0),
    ):
        with pytest.raises(PagedKVError):
            call()
    with pytest.raises(TypeError):
        schemes({"block_sizes": [16]})
