"""Tests of the retry policies of the retry storms lab."""

from fractions import Fraction
from hashlib import sha256

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.retry_policies import (
    POLICIES,
    POLICY_RULES,
    Backoff,
    RetryBudget,
    backoff_delay,
    checked_backoff,
    jitter_ceiling,
)


def test_each_policy_has_a_rule():
    assert POLICIES == ("no-retry", "immediate", "backoff", "budget")
    assert tuple(POLICY_RULES) == POLICIES


def test_the_jitter_ceiling_doubles_up_to_the_cap():
    backoff = checked_backoff(100, 350)

    assert [jitter_ceiling(backoff, retry) for retry in (1, 2, 3, 4)] == [
        100,
        200,
        350,
        350,
    ]
    with pytest.raises(DispatchError):
        jitter_ceiling(backoff, 0)


def test_the_delay_is_the_seeded_draw_in_the_ceiling():
    backoff = Backoff(1000, 8000)
    delays = [backoff_delay(7, request, 2, backoff) for request in range(200)]

    assert all(0 <= delay <= 2000 for delay in delays)
    assert len(set(delays)) > 150
    u = int.from_bytes(sha256(b"7:jitter:3:2").digest()[:8], "big")
    assert backoff_delay(7, 3, 2, backoff) == u * 2001 // 2**64


@pytest.mark.parametrize("base,cap", [(0, 5), (6, 5), (1.0, 5), (1, 10**13)])
def test_a_bad_backoff_is_refused(base, cap):
    with pytest.raises(DispatchError):
        checked_backoff(base, cap)


def test_the_budget_allows_retries_up_to_the_fraction_of_first_tries():
    budget = RetryBudget(Fraction(1, 4))

    assert not budget.allow()
    for _ in range(4):
        budget.first()
    assert budget.allow()
    assert not budget.allow()
    for _ in range(4):
        budget.first()
    assert budget.allow()
    assert (budget.first_tries, budget.retries) == (8, 2)


@pytest.mark.parametrize("ratio", [Fraction(0), Fraction(3, 2), 0.5])
def test_a_bad_budget_is_refused(ratio):
    with pytest.raises(DispatchError):
        RetryBudget(ratio)
