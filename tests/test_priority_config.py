"""Tests of the strict config of the priority classes lab."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.drift_config import load_config as load_drift_config
from ai_journey.priority_config import FIELDS, load_config, parse_config

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/priority.json"


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert {"shares", "weights", "tolerance"} <= FIELDS
    assert config.fleet == (1, 1, 1, 1)
    assert config.shares == (20, 50, 80)
    assert config.weights == (2, 4, 8)
    assert config.tolerance == "0.05"
    assert config.requests == 2000
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()
    assert len(config.statement) <= 1000


def test_the_config_uses_the_draws_and_loads_of_the_drift_lab():
    config = load_config(PATH)
    drift = load_drift_config(ROOT / "config/drift.json")

    for field in (
        "source_path",
        "source_sha256",
        "side",
        "metric",
        "seed",
        "slot_ns",
        "loads",
        "percentiles",
    ):
        assert getattr(config, field) == getattr(drift, field), field


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("weights"),
        lambda d: d.update(shares=[]),
        lambda d: d.update(shares=[0, 50]),
        lambda d: d.update(shares=[50, 100]),
        lambda d: d.update(shares=[80, 20]),
        lambda d: d.update(shares=[50, 50]),
        lambda d: d.update(shares=["50"]),
        lambda d: d.update(shares=[True]),
        lambda d: d.update(weights=[0]),
        lambda d: d.update(weights=[2.0]),
        lambda d: d.update(weights=[1001]),
        lambda d: d.update(weights=[1] * 9),
        lambda d: d.update(tolerance=0.05),
        lambda d: d.update(tolerance="0"),
        lambda d: d.update(tolerance="1"),
        lambda d: d.update(tolerance="-0.1"),
        lambda d: d.update(replicas=0),
        lambda d: d.update(replicas=17),
        lambda d: d.update(replicas="4"),
        lambda d: d.update(loads=["1"]),
        lambda d: d.update(loads=["0.8", "0.5"]),
        lambda d: d.update(name="Not A Slug"),
        lambda d: d["source"].update(sha256="ABC"),
        lambda d: d["source"].update(extra=1),
        lambda d: d.update(requests=1),
        lambda d: d.update(requests=5001),
        lambda d: d.update(percentiles=["100"]),
        lambda d: d.update(statement="x" * 1001),
        lambda d: d.update(schema_version=2),
    ],
)
def test_each_bad_field_is_refused(change):
    bad = copy.deepcopy(data())
    change(bad)

    with pytest.raises(DispatchError):
        parse_config(bad)


def test_a_config_file_that_is_not_strict_json_is_refused(tmp_path):
    path = tmp_path / "priority.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")

    with pytest.raises(DispatchError):
        load_config(path)
