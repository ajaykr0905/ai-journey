"""Tests of the two request classes of the priority classes lab."""

from hashlib import sha256

import pytest

from ai_journey.dispatch_draws import DispatchError, sample_index
from ai_journey.priority_classes import (
    BATCH,
    CLASS_RULE,
    CLASSES,
    INTERACTIVE,
    class_draw,
    request_classes,
)

SEED = 1221


def test_the_draw_follows_the_rule_with_the_first_kept_attempt():
    material = f"{SEED}:class:7:0".encode("ascii")
    value = int.from_bytes(sha256(material).digest()[:8], "big")

    assert value < 2**64 - 2**64 % 100
    assert class_draw(SEED, 7) == value % 100
    assert "SHA-256(f'{seed}:class:{i}:{t}')" in CLASS_RULE
    assert CLASSES == (INTERACTIVE, BATCH)


def test_a_request_is_interactive_when_its_draw_is_below_the_share():
    classes = request_classes(SEED, 400, 50)

    for index, name in enumerate(classes):
        assert (name == INTERACTIVE) == (class_draw(SEED, index) < 50)


def test_the_interactive_requests_of_a_small_share_stay_interactive():
    small = request_classes(SEED, 1000, 20)
    large = request_classes(SEED, 1000, 80)

    assert all(
        big == INTERACTIVE for low, big in zip(small, large) if low == INTERACTIVE
    )
    assert small.count(INTERACTIVE) < large.count(INTERACTIVE)


def test_the_share_of_interactive_requests_is_near_the_target():
    for share in (20, 50, 80):
        found = request_classes(SEED, 2000, share).count(INTERACTIVE) / 2000
        assert abs(found - share / 100) < 0.04


def test_the_class_draw_is_not_the_service_draw():
    draws = [class_draw(SEED, index) for index in range(200)]
    samples = [sample_index(SEED, index, 100) for index in range(200)]

    assert draws != samples


@pytest.mark.parametrize("share", [0, 100, -1, 50.0, True, "50"])
def test_a_share_without_both_classes_is_refused(share):
    with pytest.raises(DispatchError, match="share"):
        request_classes(SEED, 10, share)


@pytest.mark.parametrize("count", [0, -1, 2.0])
def test_a_bad_request_count_is_refused(count):
    with pytest.raises(DispatchError, match="count"):
        request_classes(SEED, count, 50)
