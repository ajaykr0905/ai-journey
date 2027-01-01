"""Tests of the signal and the thresholds of an autoscaler."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.scale_policy import (
    SIGNAL_RULE,
    SIGNALS,
    Autoscaler,
    checked_autoscaler,
    signal_value,
    wanted,
)

QUEUE = checked_autoscaler("queue-2", "queue", Fraction(2), Fraction(1, 2))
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
