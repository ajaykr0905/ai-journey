"""Tests of the strict config of the autoscaling lab."""

import copy
import json
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.dispatch_draws import DispatchError
from ai_journey.drift_config import load_config as load_drift_config
from ai_journey.scale_config import FIELDS, MAX_AUTOSCALERS, load_config, parse_config
from ai_journey.scale_policy import Limits, checked_autoscaler
from ai_journey.scale_schedule import Step

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/scale.json"
MS = 10**6


def data():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_maps_back():
    config = load_config(PATH)

    assert "autoscalers" in FIELDS and "scenarios" not in FIELDS
    assert config.steps == (
        Step(500 * MS, Fraction(2)),
        Step(500 * MS, Fraction(6)),
        Step(500 * MS, Fraction(2)),
    )
    assert config.static_fleets == (("static-mean", 4), ("static-peak", 8))
    assert config.limits == Limits(10 * MS, 20 * MS, 2, 10)
    assert config.autoscalers[2] == checked_autoscaler(
        "busy-90", "busy", Fraction(9, 10), Fraction(1, 2)
    )
    assert config.warmups_ns == (0, 10 * MS, 50 * MS, 150 * MS)
    assert config.to_mapping() == data()
    assert (ROOT / config.source_path).is_file()
    assert len(config.statement) <= 1000


def test_the_config_uses_the_draws_of_the_speed_drift_lab():
    config = load_config(PATH)
    drift = load_drift_config(ROOT / "config/drift.json")

    for field in (
        "source_path",
        "source_sha256",
        "side",
        "metric",
        "seed",
        "slot_ns",
        "percentiles",
    ):
        assert getattr(config, field) == getattr(drift, field), field


def test_the_static_fleets_bracket_the_mean_and_the_peak_load():
    config = load_config(PATH)
    total = sum(step.duration_ns for step in config.steps)
    mean = sum(step.offered * step.duration_ns for step in config.steps) / total
    peak = max(step.offered for step in config.steps)
    (_, low), (_, high) = config.static_fleets

    assert low - 1 < mean <= low < peak
    assert peak < high


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("autoscalers"),
        lambda d: d.update(autoscalers=[]),
        lambda d: d.update(autoscalers=[d["autoscalers"][0]] * 2),
        lambda d: d.update(autoscalers=[d["autoscalers"][0]] * (MAX_AUTOSCALERS + 1)),
        lambda d: d["autoscalers"][0].update(signal="latency"),
        lambda d: d["autoscalers"][0].update(up=1),
        lambda d: d["autoscalers"][0].update(down="2"),
        lambda d: d["autoscalers"][2].update(up="1.5"),
        lambda d: d["autoscalers"][0].update(extra=1),
        lambda d: d["steps"][0].update(offered=2),
        lambda d: d["steps"][0].update(duration_ns=500000001),
        lambda d: d["steps"][1].update(offered="2"),
        lambda d: d["steps"][0].pop("offered"),
        lambda d: d.update(steps=[d["steps"][0]]),
        lambda d: d.update(window_ns=0),
        lambda d: d["static_fleets"][0].update(replicas=0),
        lambda d: d["static_fleets"][0].update(name="Static"),
        lambda d: d.update(static_fleets=[d["static_fleets"][0]] * 2),
        lambda d: d.update(initial_replicas=1),
        lambda d: d.update(initial_replicas=11),
        lambda d: d["limits"].update(cooldown_ns=-1),
        lambda d: d["limits"].update(min_replicas=11),
        lambda d: d["limits"].update(interval_ns="10"),
        lambda d: d["limits"].update(extra=1),
        lambda d: d.update(warmups_ns=[10, 0]),
        lambda d: d.update(warmups_ns=[-1]),
        lambda d: d.update(warmups_ns=[0.5]),
        lambda d: d.update(name="Not A Slug"),
        lambda d: d["source"].update(sha256="ABC"),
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
    path = tmp_path / "scale.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")

    with pytest.raises(DispatchError):
        load_config(path)
