"""Tests of the strict config of the learned speeds lab."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.learned_config import FIELDS, load_config, parse_config
from ai_journey.speeds_config import FIELDS as SPEEDS_FIELDS
from ai_journey.speeds_config import load_config as load_speeds_config

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/learned.json"


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert FIELDS == SPEEDS_FIELDS | {"alphas"}
    assert config.alphas == ("0.125", "0.5", "1")
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()


def test_the_config_runs_the_fleets_and_loads_of_the_speeds_lab():
    config = load_config(PATH)
    speeds = load_speeds_config(ROOT / "config/speeds.json")

    for field in (
        "source_path",
        "source_sha256",
        "side",
        "metric",
        "seed",
        "slot_ns",
        "requests",
        "fleets",
        "loads",
        "percentiles",
    ):
        assert getattr(config, field) == getattr(speeds, field), field
    assert config.config_sha256 != speeds.config_sha256


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("alphas"),
        lambda d: d.update(alphas=[]),
        lambda d: d.update(alphas=["0"]),
        lambda d: d.update(alphas=["1.5"]),
        lambda d: d.update(alphas=["0.5", "0.125"]),
        lambda d: d.update(alphas=["0.5", "0.5"]),
        lambda d: d.update(alphas=[0.5]),
        lambda d: d.update(alphas="0.5"),
        lambda d: d.update(fleets=[[0, 1]]),
        lambda d: d.update(loads=["1"]),
        lambda d: d.update(name="Not A Slug"),
        lambda d: d["source"].update(sha256="ABC"),
        lambda d: d.update(requests=1),
    ],
)
def test_each_bad_field_is_refused(change):
    bad = copy.deepcopy(data())
    change(bad)

    with pytest.raises(DispatchError):
        parse_config(bad)


def test_a_config_file_that_is_not_strict_json_is_refused(tmp_path):
    path = tmp_path / "learned.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")

    with pytest.raises(DispatchError):
        load_config(path)
