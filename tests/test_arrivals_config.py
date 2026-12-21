"""Tests of the strict config of the open-loop arrivals lab."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.arrivals_config import load_config, parse_config
from ai_journey.arrivals_draws import ArrivalsError

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/arrivals.json"


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert config.side == "cpu-batch-1" and config.metric == "e2e_ns"
    assert config.loads == ("0.5", "0.8", "0.95", "1.1")
    assert config.requests == 400
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("seed"),
        lambda d: d.update(schema_version=2),
        lambda d: d.update(name="Not A Slug"),
        lambda d: d["source"].update(path="/etc/x.json"),
        lambda d: d["source"].update(path="../x.json"),
        lambda d: d["source"].update(sha256="ABC"),
        lambda d: d["service"].update(metric="tbt_ns"),
        lambda d: d.update(loads=["0.8", "0.5"]),
        lambda d: d.update(loads=["0"]),
        lambda d: d.update(loads=[0.5]),
        lambda d: d.update(percentiles=["100"]),
        lambda d: d.update(requests=1),
        lambda d: d.update(requests=True),
        lambda d: d.update(slot_ns=0),
    ],
)
def test_each_bad_field_is_refused(change):
    bad = copy.deepcopy(data())
    change(bad)

    with pytest.raises(ArrivalsError):
        parse_config(bad)
