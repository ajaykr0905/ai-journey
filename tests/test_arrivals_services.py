"""Tests of the service times from the recorded Day 87 report."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_journey.arrivals_config import load_config
from ai_journey.arrivals_draws import ArrivalsError
from ai_journey.arrivals_services import service_samples
from ai_journey.latency_tails_samples import side_samples

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/arrivals.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()


def test_the_service_times_are_the_e2e_samples_of_cpu_batch_1():
    found = service_samples(CONFIG, SOURCE)
    expected = side_samples(json.loads(SOURCE))["cpu-batch-1"]["e2e_ns"]

    assert found == tuple(expected)
    assert len(found) == 24
    assert min(found) > 0


def test_a_changed_source_or_a_missing_side_is_refused():
    with pytest.raises(ArrivalsError, match="SHA-256"):
        service_samples(CONFIG, SOURCE + b" ")
    with pytest.raises(ArrivalsError, match="no side"):
        service_samples(replace(CONFIG, side="cpu-batch-8"), SOURCE)
