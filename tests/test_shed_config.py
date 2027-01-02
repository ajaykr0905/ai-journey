"""Tests of the strict config of the load shedding lab."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.drift_config import load_config as load_drift_config
from ai_journey.shed_config import FIELDS, MAX_LIMITS, load_config, parse_config

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/shed.json"


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert "slo_ns" in FIELDS and "alphas" not in FIELDS
    assert config.replicas == 4
    assert config.loads == ("0.7", "0.8", "0.9", "1.0", "1.1", "1.2", "1.3")
    assert config.queue_bounds == (2, 4, 8)
    assert config.global_limits == (8, 16)
    assert config.slo_ns == 5_000_000
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()


def test_the_config_uses_the_recorded_draws_of_the_drift_lab():
    config = load_config(PATH)
    drift = load_drift_config(ROOT / "config/drift.json")

    for field in ("source_path", "source_sha256", "side", "metric", "seed", "slot_ns"):
        assert getattr(config, field) == getattr(drift, field), field


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("slo_ns"),
        lambda d: d.update(schema_version=2),
        lambda d: d.update(replicas=0),
        lambda d: d.update(replicas="4"),
        lambda d: d.update(requests=1),
        lambda d: d.update(loads=["0.7", "2.5"]),
        lambda d: d.update(loads=["0.9", "0.8"]),
        lambda d: d.update(loads=[0.7]),
        lambda d: d.update(queue_bounds=[]),
        lambda d: d.update(queue_bounds=[4, 2]),
        lambda d: d.update(queue_bounds=[2, 2]),
        lambda d: d.update(queue_bounds=[0]),
        lambda d: d.update(queue_bounds=list(range(1, MAX_LIMITS + 2))),
        lambda d: d.update(global_limits=[True]),
        lambda d: d.update(slo_ns=0),
        lambda d: d.update(slo_ns=5.0),
        lambda d: d.update(percentiles=["100"]),
        lambda d: d["source"].update(sha256="x"),
        lambda d: d["service"].update(extra="y"),
        lambda d: d.update(statement=""),
    ],
)
def test_a_bad_field_is_rejected(change):
    value = copy.deepcopy(data())
    change(value)

    with pytest.raises(DispatchError):
        parse_config(value)


def test_the_config_seal_changes_with_each_field():
    first = parse_config(data())
    value = data()
    value["slo_ns"] += 1

    assert parse_config(value).config_sha256 != first.config_sha256
