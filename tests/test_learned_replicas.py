"""Tests of the replica runs whose balancer learns the speeds."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.learned_replicas import (
    LEARNED_POLICIES,
    LEARNED_RULES,
    RESPONSE_RULE,
    run_learned,
)
from ai_journey.speeds_replicas import run_speeds

ARRIVALS = (0, 1, 2, 3, 10, 11, 12, 30)
SERVICES = (6, 2, 5, 1, 4, 7, 3, 2)
HALF = Fraction(1, 2)


def test_each_policy_has_a_rule():
    assert set(LEARNED_RULES) == set(LEARNED_POLICIES)
    assert "finish[j] <= a[i]" in RESPONSE_RULE


def test_learned_expected_delay_by_hand():
    # Request 4 sees the work times 6 at replica 0, and 4 then 2 at replica
    # 1, so e = (6, 3). The scores are 2 * 6 and 1 * 3, so it goes to 1.
    # Request 7 sees e = (25/4, 23/4) and goes to the slow replica.
    learned = run_learned(ARRIVALS, SERVICES, (1, 2), "learned-expected-delay", HALF)
    run = learned.run

    assert run.assigned == (0, 1, 0, 1, 1, 0, 1, 1)
    assert run.work == (6, 4, 5, 2, 8, 7, 6, 4)
    assert run.waits == (0, 0, 4, 2, 0, 0, 6, 0)
    assert run.finishes == (6, 5, 11, 7, 18, 18, 24, 34)
    assert run.in_replica == (0, 0, 1, 1, 0, 0, 1, 0)
    # After every response: replica 1 ends with 23/4 + (4 - 23/4) / 2.
    assert learned.estimates == (Fraction(25, 4), Fraction(39, 8))


def test_constant_service_times_give_each_replica_its_exact_work_time():
    arrivals = tuple(range(0, 600, 5))
    services = (7,) * len(arrivals)
    fleet = (1, 2, 4)
    learned = run_learned(
        arrivals, services, fleet, "learned-expected-delay", Fraction(1, 8)
    )

    used = set(learned.run.assigned)
    assert used == {0, 1, 2}
    assert learned.estimates == tuple(Fraction(7 * factor) for factor in fleet)


def test_the_run_keeps_the_rules_of_the_speeds_lab():
    # The same assignments in run_speeds give the same times.
    learned = run_learned(ARRIVALS, SERVICES, (1, 2), "learned-expected-delay", HALF)
    run = learned.run

    for index, replica in enumerate(run.assigned):
        assert run.work[index] == SERVICES[index] * (1, 2)[replica]
        assert run.starts[index] == ARRIVALS[index] + run.waits[index]
        assert run.sojourns[index] == run.waits[index] + run.work[index]
    single = run_speeds(ARRIVALS, SERVICES, (2,), "round-robin")
    alone = run_learned(ARRIVALS, SERVICES, (2,), "learned-expected-delay", HALF)
    assert alone.run.finishes == single.finishes


def test_bad_inputs_are_refused():
    with pytest.raises(DispatchError, match="policy"):
        run_learned(ARRIVALS, SERVICES, (1, 2), "shortest-queue", HALF)
    with pytest.raises(DispatchError, match="alpha"):
        run_learned(ARRIVALS, SERVICES, (1, 2), "learned-expected-delay", 0.5)
    with pytest.raises(DispatchError):
        run_learned(ARRIVALS, SERVICES, (0, 2), "learned-expected-delay", HALF)
    with pytest.raises(DispatchError):
        run_learned(ARRIVALS, SERVICES[:-1], (1, 2), "learned-expected-delay", HALF)
