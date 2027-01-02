"""Tests of the strict config of the retry storms lab."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.drift_config import load_config as load_drift_config
from ai_journey.retry_config import FIELDS, load_config, parse_config
from ai_journey.retry_policies import Backoff
from ai_journey.retry_pulse import Pulse

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/retry.json"


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert config.replicas == 4
    assert config.pulse == Pulse(1000, 1060, 5)
    assert config.backoff == Backoff(8_000_000, 64_000_000)
    assert config.timeout_ns == 8_000_000 and config.max_retries == 3
    assert str(config.ratio) == "1/10"
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()
    assert len(config.statement) <= 1000


def test_the_config_uses_the_draws_of_the_speed_drift_lab():
    config = load_config(PATH)
    drift = load_drift_config(ROOT / "config/drift.json")

    for field in ("source_path", "source_sha256", "side", "metric", "seed", "slot_ns"):
        assert getattr(config, field) == getattr(drift, field), field


@pytest.mark.parametrize("field", sorted(FIELDS))
def test_each_missing_field_is_refused(field):
    value = data()
    del value[field]
    with pytest.raises(DispatchError, match="missing"):
        parse_config(value)


@pytest.mark.parametrize(
    "path,bad",
    [
        (("extra",), 1),
        (("pulse", "extra"), 1),
        (("backoff", "extra"), 1),
        (("schema_version",), 2),
        (("name",), "Retry Storms"),
        (("requests",), 2),
        (("requests",), "3000"),
        (("replicas",), 0),
        (("loads",), ["0.5", "0.22"]),
        (("loads",), ["1"]),
        (("loads",), ["0.1", "0.5"]),
        (("pulse", "end"), 3000),
        (("pulse", "copies"), 1),
        (("pulse", "start"), 1000.0),
        (("timeout_ns",), 0),
        (("max_retries",), 9),
        (("max_retries",), True),
        (("backoff", "base_ns"), 0),
        (("backoff", "cap_ns"), 1),
        (("budget_ratio",), "0"),
        (("budget_ratio",), "1.5"),
        (("budget_ratio",), 0.1),
        (("recovery_run",), 0),
        (("recovery_run",), 3001),
        (("percentiles",), ["100"]),
    ],
)
def test_a_bad_value_is_refused(path, bad):
    value = copy.deepcopy(data())
    target = value
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    with pytest.raises(DispatchError):
        parse_config(value)


def test_too_many_pulse_copies_are_refused():
    value = data()
    value["requests"] = 5000
    value["pulse"] = {"start": 1, "end": 100, "copies": 5}
    with pytest.raises(DispatchError, match="at most"):
        parse_config(value)


def test_the_config_file_is_read_strictly(tmp_path):
    path = tmp_path / "retry.json"
    path.write_text('{"name": 1, "name": 2}', encoding="utf-8")
    with pytest.raises(DispatchError):
        load_config(path)
