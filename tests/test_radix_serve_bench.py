"""The bench warms each side up, rotates the timed passes and checks every token."""

import dataclasses
import gc
from types import SimpleNamespace

import pytest
import torch

from ai_journey import radix_serve_engine
from ai_journey.radix_serve_bench import (
    RadixServeUnavailableError,
    all_sides,
    run_bench,
    select_devices,
)
from ai_journey.radix_serve_config import MODES, WORKLOAD_NAMES, RadixServeError
from ai_journey.serve_load_bench import side_order
from test_radix_serve_config import small_config

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="needs an Apple GPU that torch reports through MPS",
)
LOAD = (1.5, 1.25, 1.0)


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


def mps_config():
    return small_config(devices=["cpu", "mps"])


@pytest.fixture(scope="module")
def cpu_run():
    return run_bench(small_config(), load_average=lambda: LOAD)


def test_the_sides_go_device_then_workload_then_mode_then_batch():
    sides = all_sides(small_config(), ("cpu", "mps"))

    assert len(sides) == 2 * 4 * 3 * 2
    assert sides[0].name == "cpu-shared-system-prompt-no-reuse-batch-1"
    assert sides[1].name == "cpu-shared-system-prompt-no-reuse-batch-2"
    assert sides[2].name == "cpu-shared-system-prompt-reuse-fcfs-batch-1"
    assert sides[-1].name == "mps-control-reuse-lpm-batch-2"
    assert [side.workload for side in sides[:24:6]] == list(WORKLOAD_NAMES)
    assert {side.mode for side in sides} == set(MODES)


@pytest.mark.parametrize(
    ("module", "require", "error", "message"),
    [
        (ImportError("no torch"), False, RadixServeUnavailableError, "CPU side"),
        (fake_torch(available=False), True, RadixServeUnavailableError, "requires"),
        (fake_torch(built=False), True, RadixServeUnavailableError, "requires"),
    ],
)
def test_a_missing_runtime_is_unavailable(module, require, error, message):
    with pytest.raises(error, match=message):
        select_devices(mps_config(), require_mps=require, importer=importer(module))


def test_the_devices_name_each_skipped_one():
    assert select_devices(mps_config(), importer=importer(fake_torch())) == (
        ("cpu", "mps"),
        (),
    )
    assert select_devices(
        mps_config(), importer=importer(fake_torch(available=False))
    ) == (("cpu",), (("mps", "mps_unavailable"),))
    with pytest.raises(RadixServeError, match="declares no mps"):
        select_devices(
            small_config(), require_mps=True, importer=importer(fake_torch())
        )


def test_a_cpu_run_checks_every_pass_and_rotates_the_timed_ones(cpu_run):
    config = small_config()
    sides = all_sides(config, ("cpu",))
    result = cpu_run

    assert result.sides == sides
    assert result.warmup_passes == len(sides)
    assert result.checked_passes == len(sides) * 4
    assert result.checked_sequences == len(sides) * 4 * 4
    assert result.mismatched_sequences == 0
    assert [(item.side, item.repeat) for item in result.passes] == [
        (index, repeat)
        for repeat in range(3)
        for index in side_order(len(sides), repeat)
    ]
    for item in result.passes:
        assert item.load_before == item.load_after == LOAD
    assert result.load_before == result.load_after == LOAD
    assert result.timer == "time.perf_counter_ns"
    assert result.cpu_threads == 1
    assert all(lead > 0 for lead in result.reference_margins)
    assert 0 < result.elapsed_ns <= 60 * 10**9


def test_the_memory_pass_of_each_side_reads_its_tree(cpu_run):
    result = cpu_run
    per_token = result.kv_bytes_per_token

    assert per_token == 2 * 2 * 32 * 4
    for side, reading in zip(result.sides, result.memory):
        assert reading.device_bytes is None
        assert all(value % per_token == 0 for value in reading.tree_bytes)
        if side.mode == "no-reuse":
            assert set(reading.tree_bytes) == {0}
        else:
            assert 0 < max(reading.tree_bytes) <= 24 * per_token
    assert result.slot_kv_bytes[:2] == (19 * per_token, 2 * 19 * per_token)


def test_a_pass_that_returns_other_tokens_stops_the_run(monkeypatch):
    real = radix_serve_engine.run_pass

    def wrong(*args, **kwargs):
        run = real(*args, **kwargs)
        changed = ((run.outputs[0][0] + 1) % 64, *run.outputs[0][1:])
        return dataclasses.replace(run, outputs=(changed, *run.outputs[1:]))

    monkeypatch.setattr(radix_serve_engine, "run_pass", wrong)
    with pytest.raises(RadixServeError, match="request 0 returned other tokens"):
        run_bench(small_config(), load_average=lambda: LOAD)


def test_a_pass_that_leaves_its_plan_stops_the_run(monkeypatch):
    real = radix_serve_engine.run_pass

    def drifted(*args, **kwargs):
        run = real(*args, **kwargs)
        return dataclasses.replace(run, hit_tokens=(1, *run.hit_tokens[1:]))

    monkeypatch.setattr(radix_serve_engine, "run_pass", drifted)
    with pytest.raises(RadixServeError, match="left its plan"):
        run_bench(small_config(), load_average=lambda: LOAD)


def test_the_budget_stops_a_run_between_passes():
    ticks = iter(range(0, 10**15, 10**9))

    with pytest.raises(RadixServeError, match="max_runtime_seconds"):
        run_bench(small_config(), clock=lambda: next(ticks), load_average=lambda: LOAD)


def test_the_run_refuses_devices_that_do_not_start_with_the_cpu():
    with pytest.raises(RadixServeError, match="start with cpu"):
        run_bench(mps_config(), devices=("mps",), load_average=lambda: LOAD)
    with pytest.raises(RadixServeError, match="start with cpu"):
        run_bench(small_config(), devices=("cpu", "mps"), load_average=lambda: LOAD)


@requires_mps
def test_an_mps_run_reads_the_allocator_on_its_memory_pass():
    result = run_bench(mps_config(), devices=("cpu", "mps"), load_average=lambda: LOAD)

    assert result.devices == ("cpu", "mps")
    for side, reading in zip(result.sides, result.memory):
        if side.device == "mps":
            assert reading.device_bytes is not None
            assert len(reading.device_bytes) == len(reading.tree_bytes) + 1
        else:
            assert reading.device_bytes is None
    assert result.mismatched_sequences == 0


def test_every_pass_runs_with_the_cyclic_collector_off(monkeypatch):
    real = radix_serve_engine.run_pass
    seen = []

    def watched(*args, **kwargs):
        seen.append(gc.isenabled())
        return real(*args, **kwargs)

    monkeypatch.setattr(radix_serve_engine, "run_pass", watched)
    run_bench(small_config(), load_average=lambda: LOAD)

    assert len(seen) == 24 * 4 and not any(seen)
    assert gc.isenabled()
