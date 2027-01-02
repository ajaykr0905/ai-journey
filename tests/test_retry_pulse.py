"""Tests of the overload pulse of the retry storms lab."""

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.retry_pulse import (
    PHASES,
    PULSE_RULE,
    Pulse,
    checked_pulse,
    pulse_requests,
)

ARRIVALS = (0, 10, 20, 30, 40, 50)


def test_each_arrival_in_the_window_brings_m_requests():
    requests = pulse_requests(ARRIVALS, Pulse(2, 4, 3))

    assert requests.times == (0, 10, 20, 20, 20, 30, 30, 30, 40, 50)
    assert requests.arrivals == (0, 1, 2, 2, 2, 3, 3, 3, 4, 5)
    assert (requests.start_ns, requests.end_ns) == (20, 40)
    assert "brings m requests" in PULSE_RULE


def test_the_phase_of_a_request_comes_from_its_arrival():
    requests = pulse_requests(ARRIVALS, Pulse(2, 4, 3))

    assert PHASES == ("before", "pulse", "after")
    assert [requests.phase(index) for index in range(10)] == [
        "before",
        "before",
        "pulse",
        "pulse",
        "pulse",
        "pulse",
        "pulse",
        "pulse",
        "after",
        "after",
    ]


@pytest.mark.parametrize(
    "start,end,copies",
    [(0, 2, 2), (2, 2, 2), (2, 6, 2), (2, 4, 1), (2, 4, 9), (2.0, 4, 2), (2, 4, True)],
)
def test_a_bad_pulse_is_refused(start, end, copies):
    with pytest.raises(DispatchError):
        checked_pulse(start, end, copies, len(ARRIVALS))
