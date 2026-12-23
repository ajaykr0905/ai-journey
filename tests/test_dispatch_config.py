"""Tests of the strict config of the replica dispatch lab."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.arrivals_config import load_config as load_arrivals_config
from ai_journey.dispatch_config import (
    load_config,
    parse_config,
    percentile_fields,
    service_fields,
    source_fields,
)
from ai_journey.dispatch_draws import DispatchError

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/dispatch.json"


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert config.side == "cpu-batch-1" and config.metric == "e2e_ns"
    assert config.replicas == (1, 2, 4, 8)
    assert config.loads == ("0.5", "0.8", "0.95")
    assert config.refresh_ns == (100000, 1000000, 10000000)
    assert config.requests == 1000
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()


def test_the_config_reads_the_source_and_the_slots_of_the_arrivals_lab():
    config = load_config(PATH)
    arrivals = load_arrivals_config(ROOT / "config/arrivals.json")

    assert (config.source_path, config.source_sha256) == (
        arrivals.source_path,
        arrivals.source_sha256,
    )
    assert (config.side, config.metric) == (arrivals.side, arrivals.metric)
    assert (config.seed, config.slot_ns) == (arrivals.seed, arrivals.slot_ns)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("replicas"),
        lambda d: d.update(schema_version=2),
        lambda d: d.update(name="Not A Slug"),
        lambda d: d.update(statement=""),
        lambda d: d["source"].update(path="/etc/x.json"),
        lambda d: d["source"].update(path="../x.json"),
        lambda d: d["source"].update(sha256="ABC"),
        lambda d: d["source"].update(extra=1),
        lambda d: d["service"].update(metric="tbt_ns"),
        lambda d: d.update(replicas=[]),
        lambda d: d.update(replicas=[2, 1]),
        lambda d: d.update(replicas=[0, 1]),
        lambda d: d.update(replicas=[1, 65]),
        lambda d: d.update(replicas=[1, True]),
        lambda d: d.update(loads=["0.8", "0.5"]),
        lambda d: d.update(loads=["0"]),
        lambda d: d.update(loads=["1"]),
        lambda d: d.update(loads=[0.5]),
        lambda d: d.pop("refresh_ns"),
        lambda d: d.update(refresh_ns=[]),
        lambda d: d.update(refresh_ns=[0]),
        lambda d: d.update(refresh_ns=[1000, 100]),
        lambda d: d.update(refresh_ns=[True]),
        lambda d: d.update(refresh_ns=[10**12 + 1]),
        lambda d: d.update(refresh_ns="100000"),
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


def test_a_config_file_that_is_not_strict_json_is_refused(tmp_path):
    path = tmp_path / "dispatch.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")

    with pytest.raises(DispatchError):
        load_config(path)


def test_the_shared_field_checks_give_the_config_values():
    config = load_config(PATH)
    raw = data()

    assert source_fields(raw["source"]) == (config.source_path, config.source_sha256)
    assert service_fields(raw["service"]) == (config.side, config.metric)
    assert percentile_fields(raw["percentiles"]) == config.percentiles
    with pytest.raises(DispatchError, match="relative"):
        source_fields({"path": "../x.json", "sha256": config.source_sha256})
    with pytest.raises(DispatchError, match="metric"):
        service_fields({"side": "cpu-batch-1", "metric": "tbt_ns"})
    with pytest.raises(DispatchError, match="below 100"):
        percentile_fields(["50", "100"])
