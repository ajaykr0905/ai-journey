"""Tests of the strict config of the hedged requests lab."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.hedge_config import FIELDS, load_config, parse_config
from ai_journey.speeds_config import load_config as load_speeds_config

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/hedge.json"


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert {"delays", "modes", "fleets"} <= FIELDS
    assert config.delays == ("50", "90", "95")
    assert config.modes == ("cancel", "no-cancel")
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()
    assert len(config.statement) <= 1000


def test_the_config_uses_the_draws_fleets_and_loads_of_the_speeds_lab():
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


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("delays"),
        lambda d: d.update(delays=[]),
        lambda d: d.update(delays=["0"]),
        lambda d: d.update(delays=["100"]),
        lambda d: d.update(delays=["90", "50"]),
        lambda d: d.update(delays=[50]),
        lambda d: d.update(modes=[]),
        lambda d: d.update(modes=["no-cancel", "cancel"]),
        lambda d: d.update(modes=["cancel", "cancel"]),
        lambda d: d.update(modes=["both"]),
        lambda d: d.update(modes="cancel"),
        lambda d: d.update(fleets=[[1]]),
        lambda d: d.update(fleets=[[1, 1], [1, 1]]),
        lambda d: d.update(fleets=[[1, 1, 1, 17]]),
        lambda d: d.update(fleets=[[1, 1.0]]),
        lambda d: d.update(loads=["1"]),
        lambda d: d.update(name="Not A Slug"),
        lambda d: d["source"].update(sha256="ABC"),
        lambda d: d["service"].update(extra=1),
        lambda d: d.update(requests=1),
        lambda d: d.update(seed="1221"),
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
    path = tmp_path / "hedge.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")

    with pytest.raises(DispatchError):
        load_config(path)
