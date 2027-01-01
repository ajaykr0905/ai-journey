"""Tests of the strict config of the speed drift lab."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.drift_config import FIELDS, MAX_SCENARIOS, load_config, parse_config
from ai_journey.drift_schedule import checked_scenario
from ai_journey.learned_config import load_config as load_learned_config

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/drift.json"


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert "scenarios" in FIELDS and "fleets" not in FIELDS
    assert config.scenarios == (
        checked_scenario("slow-down", [1, 1, 1, 1], [1, 1, 1, 4]),
        checked_scenario("recovery", [1, 1, 1, 4], [1, 1, 1, 1]),
        checked_scenario("move", [1, 1, 1, 4], [4, 1, 1, 1]),
    )
    assert config.change_request == 500
    assert config.probe_every == 50
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()
    assert len(config.statement) <= 1000


def test_the_config_uses_the_draws_loads_and_alphas_of_the_learned_lab():
    config = load_config(PATH)
    learned = load_learned_config(ROOT / "config/learned.json")

    for field in (
        "source_path",
        "source_sha256",
        "side",
        "metric",
        "seed",
        "slot_ns",
        "requests",
        "loads",
        "alphas",
        "percentiles",
    ):
        assert getattr(config, field) == getattr(learned, field), field
    # Each scenario has the capacity of the fleet 1-1-1-4 of the learned lab.
    assert {scenario.load_fleet for scenario in config.scenarios} == {(1, 1, 1, 4)}


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("scenarios"),
        lambda d: d.update(scenarios=[]),
        lambda d: d.update(scenarios=[d["scenarios"][0]] * 2),
        lambda d: d.update(scenarios=[d["scenarios"][0]] * (MAX_SCENARIOS + 1)),
        lambda d: d["scenarios"][0].update(after=[1, 1, 1, 1]),
        lambda d: d["scenarios"][0].update(after=[1, 1, 4]),
        lambda d: d["scenarios"][0].update(name="Slow Down"),
        lambda d: d["scenarios"][0].update(extra=1),
        lambda d: d["scenarios"].__setitem__(0, [1, 1, 1, 1]),
        lambda d: d.update(change_request=0),
        lambda d: d.update(change_request=1000),
        lambda d: d.update(change_request="500"),
        lambda d: d.update(probe_every=1),
        lambda d: d.update(probe_every=1001),
        lambda d: d.update(probe_every=50.0),
        lambda d: d.update(alphas=["0"]),
        lambda d: d.update(alphas=["0.5", "0.125"]),
        lambda d: d.update(loads=["1"]),
        lambda d: d.update(name="Not A Slug"),
        lambda d: d["source"].update(sha256="ABC"),
        lambda d: d.update(requests=1),
        lambda d: d.update(percentiles=["100"]),
        lambda d: d.update(statement="x" * 1001),
    ],
)
def test_each_bad_field_is_refused(change):
    bad = copy.deepcopy(data())
    change(bad)

    with pytest.raises(DispatchError):
        parse_config(bad)


def test_a_config_file_that_is_not_strict_json_is_refused(tmp_path):
    path = tmp_path / "drift.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")

    with pytest.raises(DispatchError):
        load_config(path)
