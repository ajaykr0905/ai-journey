"""Tests of the phases of a run before and after the change."""

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.drift_phases import PHASE_RULE, PHASES, phase_block, phase_requests
from ai_journey.drift_replicas import run_drift
from ai_journey.drift_schedule import checked_scenario

ARRIVALS = (0, 1, 2, 3, 10, 11, 12, 30)
SERVICES = (6, 2, 5, 1, 4, 7, 3, 2)
SLOWER = checked_scenario("slower", [1, 1], [1, 2])
RUN = run_drift(ARRIVALS, SERVICES, SLOWER, 10, "shortest-queue")


def test_the_phases_split_the_requests_by_their_arrival():
    assert PHASES == ("before", "after")
    assert "a[i] < T" in PHASE_RULE
    assert phase_requests(RUN, "before") == (0, 1, 2, 3)
    assert phase_requests(RUN, "after") == (4, 5, 6, 7)
    late = run_drift(ARRIVALS, SERVICES, SLOWER, 11, "shortest-queue")
    assert phase_requests(late, "before") == (0, 1, 2, 3, 4)


def test_a_phase_block_by_hand():
    # After the change: the waits 0, 0, 6 and 0, the sojourn times 8, 7, 9
    # and 2, and the replicas 1, 0, 0 and 0.
    block = phase_block(RUN, "after", ("50", "99"))

    assert block == {
        "phase": "after",
        "requests": 4,
        "mean_wait_ns": "1.5",
        "mean_sojourn_ns": "6.5",
        "waited": 1,
        "percentiles": [
            {"percentile": "50", "is_maximum": False, "wait_ns": 0, "sojourn_ns": 7},
            {"percentile": "99", "is_maximum": True, "wait_ns": 6, "sojourn_ns": 9},
        ],
        "requests_per_replica": [3, 1],
        "busy_ns": [12, 8],
    }
    before = phase_block(RUN, "before", ("50",))
    assert before["requests_per_replica"] == [2, 2]
    assert before["mean_wait_ns"] == "1.0"


def test_a_bad_phase_or_an_empty_phase_is_refused():
    with pytest.raises(DispatchError):
        phase_block(RUN, "during", ("50",))
    early = run_drift(ARRIVALS, SERVICES, SLOWER, 0, "shortest-queue")
    with pytest.raises(DispatchError):
        phase_block(early, "before", ("50",))
