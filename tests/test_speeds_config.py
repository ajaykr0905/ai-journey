"""Tests of the strict config of the replica speeds lab."""

import copy
import json
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.dispatch_config import load_config as load_dispatch_config
from ai_journey.dispatch_draws import DispatchError
from ai_journey.dispatch_services import service_samples
from ai_journey.speeds_config import MAX_FLEETS, load_config, parse_config
from ai_journey.speeds_model import probability_for_load

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/speeds.json"


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert config.fleets == ((1, 1, 1, 1), (1, 1, 1, 2), (1, 1, 2, 2), (1, 1, 1, 4))
    assert config.loads == ("0.5", "0.8", "0.95")
    assert config.requests == 1000
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()


def test_the_config_reads_the_source_and_the_slots_of_the_dispatch_lab():
    config = load_config(PATH)
    dispatch = load_dispatch_config(ROOT / "config/dispatch.json")

    assert (config.source_path, config.source_sha256) == (
        dispatch.source_path,
        dispatch.source_sha256,
    )
    assert (config.side, config.metric) == (dispatch.side, dispatch.metric)
    assert (config.seed, config.slot_ns) == (dispatch.seed, dispatch.slot_ns)
    assert config.percentiles == dispatch.percentiles


def test_each_fleet_and_load_has_a_slot_probability_below_1():
    config = load_config(PATH)
    payload = (ROOT / config.source_path).read_bytes()
    samples = service_samples(config, payload)

    for fleet in config.fleets:
        for load in config.loads:
            assert (
                0
                < probability_for_load(Fraction(load), fleet, config.slot_ns, samples)
                < 1
            )


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("fleets"),
        lambda d: d.update(schema_version=2),
        lambda d: d.update(name="Not A Slug"),
        lambda d: d.update(statement=""),
        lambda d: d["source"].update(path="../x.json"),
        lambda d: d["source"].update(sha256="ABC"),
        lambda d: d["service"].update(metric="tbt_ns"),
        lambda d: d.update(fleets=[]),
        lambda d: d.update(fleets=[[1, 2]] * 2),
        lambda d: d.update(fleets=[[1, 2], [2, 3]] * 5),
        lambda d: d.update(fleets=[[]]),
        lambda d: d.update(fleets=[[0, 1]]),
        lambda d: d.update(fleets=[[1, 17]]),
        lambda d: d.update(fleets=[[1, True]]),
        lambda d: d.update(fleets=[[1, 1.0]]),
        lambda d: d.update(fleets=["1111"]),
        lambda d: d.update(fleets=[[1] * 65]),
        lambda d: d.update(loads=["0.8", "0.5"]),
        lambda d: d.update(loads=["0"]),
        lambda d: d.update(loads=["1"]),
        lambda d: d.update(loads=[0.5]),
        lambda d: d.update(percentiles=["100"]),
        lambda d: d.update(requests=1),
        lambda d: d.update(requests=True),
        lambda d: d.update(slot_ns=0),
        lambda d: d.update(seed=-1),
    ],
)
def test_each_bad_field_is_refused(change):
    bad = copy.deepcopy(data())
    change(bad)

    with pytest.raises(DispatchError):
        parse_config(bad)


def test_the_fleet_limit_is_8():
    assert MAX_FLEETS == 8
    good = copy.deepcopy(data())
    good["fleets"] = [[1, factor] for factor in range(1, 9)]

    assert len(parse_config(good).fleets) == 8


def test_a_config_file_that_is_not_strict_json_is_refused(tmp_path):
    path = tmp_path / "speeds.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")

    with pytest.raises(DispatchError):
        load_config(path)
