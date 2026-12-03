"""The bench warms each side up, rotates the timed passes and checks tokens."""

import itertools
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ai_journey import serve_load_engine
from ai_journey.serve_load_bench import (
    ServeLoadUnavailableError,
    device_status,
    run_bench,
    select_devices,
    side_order,
)
from ai_journey.serve_load_config import ServeLoadError, parse_config
from ai_journey.serve_load_mix import build_mix, closed_loop_schedule
from test_serve_load_config import small_config, small_mapping

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="needs an Apple GPU that torch reports through MPS",
)
LOAD = (1.5, 1.25, 1.0)
ROOT = Path(__file__).resolve().parents[1]


def fake_torch(built=True, available=True):
    mps = SimpleNamespace(is_built=lambda: built, is_available=lambda: available)
    return SimpleNamespace(backends=SimpleNamespace(mps=mps))


def importer(module):
    def import_module(name):
        assert name == "torch"
        if isinstance(module, Exception):
            raise module
        return module

    return import_module


def test_each_repeat_visits_the_sides_shifted_by_the_repeat():
    assert side_order(3, 0) == (0, 1, 2)
    assert side_order(3, 1) == (1, 2, 0)
    assert side_order(3, 5) == (2, 0, 1)
    assert side_order(1, 4) == (0,)
    with pytest.raises(ServeLoadError):
        side_order(0, 0)
    with pytest.raises(ServeLoadError):
        side_order(3, -1)


@pytest.mark.parametrize(
    ("device", "module", "reason"),
    [
        ("cpu", fake_torch(available=False), None),
        ("cpu", ImportError("no torch"), "torch_not_importable"),
        ("mps", fake_torch(), None),
        ("mps", fake_torch(built=False), "pytorch_without_mps"),
        ("mps", fake_torch(available=False), "mps_unavailable"),
        ("cuda", fake_torch(), "unsupported_device"),
    ],
)
def test_device_status_names_why_a_device_cannot_run(device, module, reason):
    assert device_status(device, importer(module)) == reason


def test_select_devices_skips_or_requires_mps():
    config = parse_config(small_mapping(devices=["cpu", "mps"]))
    missing = importer(fake_torch(available=False))

    assert select_devices(config, importer=importer(fake_torch())) == (
        ("cpu", "mps"),
        (),
    )
    assert select_devices(config, importer=missing) == (
        ("cpu",),
        (("mps", "mps_unavailable"),),
    )
    with pytest.raises(ServeLoadUnavailableError, match="mps_unavailable"):
        select_devices(config, require_mps=True, importer=missing)
    with pytest.raises(ServeLoadError, match="declares no mps") as raised:
        select_devices(
            small_config(), require_mps=True, importer=importer(fake_torch())
        )
    assert not isinstance(raised.value, ServeLoadUnavailableError)
    with pytest.raises(ServeLoadUnavailableError, match="torch_not_importable"):
        select_devices(config, importer=importer(ImportError("no torch")))


@pytest.fixture(scope="module")
def measured():
    config = small_config()
    threads = torch.get_num_threads()
    result = run_bench(config, load_average=lambda: LOAD)
    assert torch.get_num_threads() == threads
    return config, result


def test_a_cpu_run_times_every_side_in_the_rotated_order(measured):
    config, result = measured
    plan = config.load
    sides = len(plan.batch_sizes)

    assert result.devices == ("cpu",)
    assert [side.name for side in result.sides] == [
        "cpu-batch-1",
        "cpu-batch-2",
        "cpu-batch-4",
    ]
    assert [item.side for item in result.passes] == [
        index for repeat in range(plan.repeats) for index in side_order(sides, repeat)
    ]
    assert [item.repeat for item in result.passes] == [
        repeat for repeat in range(plan.repeats) for _ in range(sides)
    ]
    assert result.warmup_passes == plan.warmup * sides
    assert result.checked_passes == result.warmup_passes + plan.repeats * sides
    assert result.mismatched_passes == 0
    assert result.timer == "time.perf_counter_ns"
    assert result.cpu_threads == plan.cpu_threads
    assert result.load_before == result.load_after == LOAD


def test_each_pass_keeps_one_duration_for_each_tick(measured):
    config, result = measured
    requests = build_mix(config)

    for item in result.passes:
        side = result.sides[item.side]
        schedule = closed_loop_schedule(requests, side.batch_size, config.slot_tokens)
        assert len(item.tick_ns) == len(schedule.ticks)
        assert all(type(value) is int and value > 0 for value in item.tick_ns)
        assert item.load_before == item.load_after == LOAD
    assert sum(sum(item.tick_ns) for item in result.passes) < result.elapsed_ns
    assert result.reference_outputs == serve_load_engine.reference_outputs(
        serve_load_engine.build_model(config.model), requests
    )
    assert result.reference_margin > 0
    assert len(result.model_sha256) == 64
    assert len(result.kv_bytes) == len(result.sides)


def test_an_injected_clock_is_named_injected():
    counter = itertools.count(step=1000)

    result = run_bench(
        small_config(repeats=3, warmup=0),
        clock=lambda: next(counter),
        load_average=lambda: LOAD,
    )

    assert result.timer == "injected"
    assert {value for item in result.passes for value in item.tick_ns} == {1000}


def test_a_pass_that_returns_other_tokens_stops_the_run(monkeypatch):
    real = serve_load_engine.run_schedule

    def wrong(engine, requests, schedule, *, clock):
        run = real(engine, requests, schedule, clock=clock)
        first = ((run.outputs[0][0] + 1) % 32,) + run.outputs[0][1:]
        return serve_load_engine.EngineRun(run.tick_ns, (first, *run.outputs[1:]))

    monkeypatch.setattr(serve_load_engine, "run_schedule", wrong)

    with pytest.raises(ServeLoadError, match="cpu-batch-1 warmup pass: request 0"):
        run_bench(small_config(), load_average=lambda: LOAD)


def test_the_budget_stops_a_run_between_passes():
    clock = itertools.count(step=10**9)

    with pytest.raises(ServeLoadError, match="max_runtime_seconds=60"):
        run_bench(small_config(), clock=lambda: next(clock), load_average=lambda: LOAD)


@pytest.mark.parametrize("devices", [(), ("mps",), ("cpu", "mps"), ("cpu", "cpu")])
def test_the_devices_must_be_declared_and_start_with_the_cpu(devices):
    with pytest.raises(ServeLoadError, match="devices"):
        run_bench(small_config(), devices=devices, load_average=lambda: LOAD)


def test_a_bad_load_average_stops_the_run_before_any_pass():
    with pytest.raises(ServeLoadError, match="load average"):
        run_bench(small_config(), load_average=lambda: (1.0, 2.0))


@pytest.mark.parametrize("lead", [0.0, -0.001, float("nan")])
def test_a_reference_lead_not_above_zero_stops_the_run_before_any_pass(
    monkeypatch, lead
):
    def no_pass(*arguments, **keywords):
        raise AssertionError("no pass may run")

    monkeypatch.setattr(serve_load_engine, "reference_margin", lambda *_: lead)
    monkeypatch.setattr(serve_load_engine, "run_schedule", no_pass)

    with pytest.raises(ServeLoadError, match="reference lead must be above zero"):
        run_bench(small_config(), load_average=lambda: LOAD)


def test_without_a_load_average_the_run_reads_os_getloadavg(monkeypatch):
    monkeypatch.setattr(os, "getloadavg", lambda: LOAD)

    result = run_bench(small_config(repeats=3, warmup=0))

    assert result.load_before == result.load_after == LOAD


def test_the_records_import_without_torch_or_os_getloadavg():
    code = (
        "import os, sys; del os.getloadavg; sys.modules['torch'] = None; "
        "from ai_journey.serve_load_bench import side_order; "
        "print(side_order(3, 1))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "(1, 2, 0)"


@requires_mps
def test_a_cpu_and_mps_run_returns_the_reference_on_both_devices():
    config = parse_config(small_mapping(devices=["cpu", "mps"], repeats=3))

    result = run_bench(config, devices=("cpu", "mps"), load_average=lambda: LOAD)

    assert result.devices == ("cpu", "mps")
    assert [side.device for side in result.sides] == ["cpu"] * 3 + ["mps"] * 3
    assert len(result.passes) == 3 * 6
    assert result.checked_passes == 6 + 18
