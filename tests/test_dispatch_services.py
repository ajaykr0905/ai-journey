"""Tests of the service times from the recorded Day 87 report."""

from collections import Counter
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.arrivals_config import load_config as load_arrivals_config
from ai_journey.arrivals_services import service_samples as arrivals_samples
from ai_journey.dispatch_config import load_config
from ai_journey.dispatch_draws import DispatchError, sample_index
from ai_journey.dispatch_services import service_samples, service_times

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/dispatch.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()


def test_the_samples_are_the_samples_of_the_arrivals_lab():
    arrivals = load_arrivals_config(ROOT / "config/arrivals.json")

    assert service_samples(CONFIG, SOURCE) == arrivals_samples(arrivals, SOURCE)
    assert len(service_samples(CONFIG, SOURCE)) == 24


def test_each_request_gets_the_sample_of_its_seeded_draw():
    samples = service_samples(CONFIG, SOURCE)
    times = service_times(CONFIG, SOURCE)

    assert len(times) == CONFIG.requests == 1000
    assert times == tuple(
        samples[sample_index(CONFIG.seed, index, 24)] for index in range(1000)
    )


def test_the_draws_use_every_sample_near_evenly():
    samples = service_samples(CONFIG, SOURCE)
    found = Counter(
        sample_index(CONFIG.seed, index, 24) for index in range(CONFIG.requests)
    )

    assert sorted(found) == list(range(24))
    # Each sample comes up near 1000 / 24 times.
    assert all(20 <= value <= 65 for value in found.values()), found
    drawn = Fraction(sum(service_times(CONFIG, SOURCE)), CONFIG.requests)
    recorded = Fraction(sum(samples), len(samples))
    assert abs(drawn / recorded - 1) < Fraction(1, 20)


def test_a_changed_source_or_a_missing_side_is_refused():
    with pytest.raises(DispatchError, match="SHA-256"):
        service_times(CONFIG, SOURCE + b" ")
    with pytest.raises(DispatchError, match="no side"):
        service_times(replace(CONFIG, side="cpu-batch-8"), SOURCE)
