"""Tests of the signal and the thresholds of an autoscaler."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.scale_policy import (
    SIGNAL_RULE,
    SIGNALS,
    LIMITS_RULE,
    Autoscaler,
    Limits,
    checked_autoscaler,
    checked_limits,
    decide,
    signal_value,
    wanted,
)

QUEUE = checked_autoscaler("queue-2", "queue", Fraction(2), Fraction(1, 2))
LIMITS = checked_limits(10, 30, 1, 4)
BUSY = checked_autoscaler("busy-80", "busy", Fraction(4, 5), Fraction(2, 5))


def test_the_rule_names_both_signals():
    assert SIGNALS == ("queue", "busy")
    assert "(waiting + in service) / provisioned" in SIGNAL_RULE
    assert "(replicas in service) / provisioned" in SIGNAL_RULE


def test_an_autoscaler_keeps_its_fields():
    assert QUEUE == Autoscaler("queue-2", "queue", Fraction(2), Fraction(1, 2))


def test_the_queue_signal_counts_each_request_in_the_system():
    assert signal_value(QUEUE, 9, 3, 4) == Fraction(9, 4)
    assert wanted(QUEUE, Fraction(9, 4)) == 1
    assert wanted(QUEUE, Fraction(2)) == 0
    assert wanted(QUEUE, Fraction(1, 2)) == 0
    assert wanted(QUEUE, Fraction(1, 4)) == -1


def test_the_busy_signal_is_the_utilization_at_the_check():
    assert signal_value(BUSY, 9, 3, 4) == Fraction(3, 4)
    assert wanted(BUSY, Fraction(3, 4)) == 0
    assert wanted(BUSY, Fraction(1)) == 1
    assert wanted(BUSY, Fraction(1, 4)) == -1


def test_a_check_needs_a_provisioned_replica():
    with pytest.raises(DispatchError):
        signal_value(QUEUE, 1, 0, 0)


@pytest.mark.parametrize(
    "fields",
    [
        ("Queue", "queue", Fraction(2), Fraction(1)),
        ("q", "latency", Fraction(2), Fraction(1)),
        ("q", "queue", 2, Fraction(1)),
        ("q", "queue", Fraction(1), Fraction(1)),
        ("q", "queue", Fraction(2), Fraction(-1)),
        ("q", "busy", Fraction(3, 2), Fraction(1, 2)),
    ],
)
def test_a_bad_autoscaler_is_refused(fields):
    with pytest.raises(DispatchError):
        checked_autoscaler(*fields)


def test_the_limits_rule_names_the_bounds_and_the_cooldown():
    assert "min <= provisioned + move <= max" in LIMITS_RULE
    assert "cooldown_ns after the last scale event" in LIMITS_RULE
    assert LIMITS == Limits(10, 30, 1, 4)


def test_a_move_stays_inside_the_bounds():
    assert decide(QUEUE, LIMITS, Fraction(3), 3, 100, None) == 1
    assert decide(QUEUE, LIMITS, Fraction(3), 4, 100, None) == 0
    assert decide(QUEUE, LIMITS, Fraction(0), 2, 100, None) == -1
    assert decide(QUEUE, LIMITS, Fraction(0), 1, 100, None) == 0


def test_the_cooldown_holds_a_move_after_a_scale_event():
    assert decide(QUEUE, LIMITS, Fraction(3), 2, 100, 80) == 0
    assert decide(QUEUE, LIMITS, Fraction(3), 2, 110, 80) == 1
    assert decide(QUEUE, LIMITS, Fraction(0), 2, 109, 80) == 0
    assert decide(QUEUE, LIMITS, Fraction(1), 2, 100, 0) == 0


@pytest.mark.parametrize(
    "fields",
    [
        (0, 0, 1, 2),
        (10, -1, 1, 2),
        (10, 0, 0, 2),
        (10, 0, 3, 2),
        (10, 0, 1, 65),
        (10.0, 0, 1, 2),
    ],
)
def test_bad_limits_are_refused(fields):
    with pytest.raises(DispatchError):
        checked_limits(*fields)
