"""Tests of the seeded replica choices."""

from collections import Counter
from hashlib import sha256

import pytest

from ai_journey.dispatch_draws import DispatchError, choice, sample_index, two_choices


def by_hand(seed, request, draw, attempt):
    material = f"{seed}:replica:{request}:{draw}:{attempt}".encode("ascii")
    return int.from_bytes(sha256(material).digest()[:8], "big")


def test_a_choice_is_the_first_kept_draw_modulo_the_count():
    for request in range(50):
        assert choice(7, request, 0, 5) == by_hand(7, request, 0, 0) % 5


def test_a_refused_draw_moves_to_the_next_attempt():
    # Near half of the 64-bit values are refused for this count.
    count = 2**63 + 1
    limit = 2**64 - 2**64 % count
    refused = [request for request in range(40) if by_hand(3, request, 0, 0) >= limit]

    assert refused
    for request in refused:
        kept = next(
            value
            for value in (by_hand(3, request, 0, attempt) for attempt in range(64))
            if value < limit
        )
        assert choice(3, request, 0, count) == kept % count


def test_choices_are_near_uniform_over_the_replicas():
    found = Counter(choice(1221, request, 0, 8) for request in range(8000))

    assert sorted(found) == list(range(8))
    assert all(900 <= value <= 1100 for value in found.values()), found


def test_one_replica_is_always_the_choice():
    assert {choice(5, request, 0, 1) for request in range(20)} == {0}
    assert two_choices(5, 0, 1) == (0, 0)


def test_two_choices_are_two_different_replicas():
    pairs = [two_choices(1221, request, 4) for request in range(6000)]

    assert all(first != second for first, second in pairs)
    assert all(0 <= value < 4 for pair in pairs for value in pair)
    found = Counter(pairs)
    # Each of the 12 ordered pairs comes up near 6000 / 12 = 500 times.
    assert len(found) == 12
    assert all(400 <= value <= 600 for value in found.values()), found


def test_the_second_choice_skips_the_first():
    for request in range(30):
        first, second = two_choices(9, request, 6)
        assert first == choice(9, request, 0, 6)
        lower = choice(9, request, 1, 5)
        assert second == (lower + 1 if lower >= first else lower)


def test_a_sample_index_is_a_draw_of_its_own_stream():
    for request in range(40):
        material = f"5:service:{request}:0".encode("ascii")
        value = int.from_bytes(sha256(material).digest()[:8], "big")
        assert sample_index(5, request, 24) == value % 24
    replicas = [choice(5, request, 0, 24) for request in range(40)]
    samples = [sample_index(5, request, 24) for request in range(40)]
    assert replicas != samples


def test_other_seeds_give_other_choices():
    one = [choice(1, request, 0, 8) for request in range(64)]
    two = [choice(2, request, 0, 8) for request in range(64)]

    assert one != two


@pytest.mark.parametrize(
    "seed,index,draw,count",
    [
        (-1, 0, 0, 2),
        (0, -1, 0, 2),
        (0, 0, -1, 2),
        (0, 0, 0, 0),
        (0, 0, 0, 2**64 + 1),
        (True, 0, 0, 2),
        (0, 1.0, 0, 2),
        (0, 0, 0, "2"),
    ],
)
def test_bad_choice_inputs_are_refused(seed, index, draw, count):
    with pytest.raises(DispatchError):
        choice(seed, index, draw, count)
