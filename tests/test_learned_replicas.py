"""Tests of the replica runs whose balancer learns the speeds."""

from fractions import Fraction

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.learned_replicas import (
    LEARNED_POLICIES,
    LEARNED_RULES,
    RESPONSE_RULE,
    WEIGHT_SCALE,
    learned_weights,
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
    # Request 7 sees e = (6, 5) and goes to the slow replica.
    learned = run_learned(ARRIVALS, SERVICES, (1, 2), "learned-expected-delay", HALF)
    run = learned.run

    assert run.assigned == (0, 1, 0, 1, 1, 0, 1, 1)
    assert run.work == (6, 4, 5, 2, 8, 7, 6, 4)
    assert run.waits == (0, 0, 4, 2, 0, 0, 6, 0)
    assert run.finishes == (6, 5, 11, 7, 18, 18, 24, 34)
    assert run.in_replica == (0, 0, 1, 1, 0, 0, 1, 0)
    # After every response: replica 1 ends with 5 + round((4 - 5) / 2) = 5.
    assert learned.estimates == (6, 5)


def test_learned_weighted_round_robin_by_hand():
    # The weights start at 1 and 1. Request 4 sees e = (6, 3), so the weights
    # are 1/6 and 1/3 and it goes to the slow replica. Request 7 sees e =
    # (6, 5) and goes to the slow replica too.
    learned = run_learned(
        ARRIVALS, SERVICES, (1, 2), "learned-weighted-round-robin", HALF
    )
    run = learned.run

    assert run.assigned == (0, 1, 0, 1, 1, 0, 1, 1)
    assert run.work == (6, 4, 5, 2, 8, 7, 6, 4)
    assert run.waits == (0, 0, 4, 2, 0, 0, 6, 0)
    assert run.finishes == (6, 5, 11, 7, 18, 18, 24, 34)
    assert learned.estimates == (6, 5)


def test_the_learned_weights_are_integers_in_the_ratio_of_the_speeds():
    assert WEIGHT_SCALE == 10**6
    assert learned_weights((Fraction(6), Fraction(3))) == (500000, 1000000)
    assert learned_weights((Fraction(19, 2),)) == (1000000,)
    assert learned_weights((Fraction(1), Fraction(10**7))) == (1000000, 1)
    assert (
        "round(10**6 * min(e) / e[r])"
        in (LEARNED_RULES["learned-weighted-round-robin"])
    )


def test_the_first_responses_do_not_starve_the_first_replicas():
    # Before a response, each estimate is 1. The first response sets the
    # estimates near 10**6 ns. Weights that do not keep one scale leave the
    # first replicas with a current value far below 0 for the whole run.
    arrivals = tuple(range(0, 400_000_000, 1_000_000))
    services = tuple(600_000 + (37_000 * index) % 900_000 for index in range(400))
    learned = run_learned(
        arrivals, services, (1, 1, 1, 1), "learned-weighted-round-robin", HALF
    )

    assert min(learned.run.per_replica) >= 90


def test_learned_weighted_round_robin_learns_the_ratio_of_the_speeds():
    # Constant service times give the weights 1/7, 1/7, 1/7 and 1/28 once
    # each replica has a response, so the slow replica gets 1 in 13.
    arrivals = tuple(range(0, 13000, 10))
    services = (7,) * len(arrivals)
    learned = run_learned(
        arrivals, services, (1, 1, 1, 4), "learned-weighted-round-robin", HALF
    )
    counts = learned.run.per_replica

    assert sum(counts) == 1300
    assert abs(counts[3] - 100) <= 3
    assert learned.estimates == (7, 7, 7, 28)


def test_peak_ewma_by_hand():
    # Request 5 sees the response time 9 of request 2, above the estimate 6,
    # so the peak form jumps to 9. The scores are 1 * 9 and 2 * 4, so it
    # goes to the slow replica and waits there.
    learned = run_learned(ARRIVALS, SERVICES, (1, 2), "peak-ewma", HALF)
    run = learned.run

    assert run.assigned == (0, 1, 0, 1, 1, 1, 0, 0)
    assert run.work == (6, 4, 5, 2, 8, 14, 3, 2)
    assert run.waits == (0, 0, 4, 2, 0, 7, 0, 0)
    assert run.finishes == (6, 5, 11, 7, 18, 32, 15, 32)
    assert run.in_replica == (0, 0, 1, 1, 0, 1, 0, 0)
    # The estimates of peak-ewma are response times: replica 1 ends at 21.
    assert learned.estimates == (4, 21)


def test_constant_service_times_give_each_replica_its_exact_work_time():
    arrivals = tuple(range(0, 600, 5))
    services = (7,) * len(arrivals)
    fleet = (1, 2, 4)
    learned = run_learned(
        arrivals, services, fleet, "learned-expected-delay", Fraction(1, 8)
    )

    used = set(learned.run.assigned)
    assert used == {0, 1, 2}
    assert learned.estimates == tuple(7 * factor for factor in fleet)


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
