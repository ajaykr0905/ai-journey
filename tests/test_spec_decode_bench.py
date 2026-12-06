"""The bench warms each side up, rotates the timed passes and checks tokens."""

import itertools
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ai_journey import serve_load_engine, spec_decode_engine
from ai_journey.serve_load_bench import side_order
from ai_journey.spec_decode_bench import (
    Side,
    SpecDecodeUnavailableError,
    run_bench,
    select_devices,
    sides_of,
)
from ai_journey.spec_decode_config import SpecDecodeError, parse_config
from ai_journey.spec_decode_mix import build_mix
from test_spec_decode_config import small_config, small_mapping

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


def test_each_device_has_a_plain_side_then_both_drafters_at_each_k():
    names = [side.name for side in sides_of(small_config(), ("cpu", "mps"))]

    assert names == [
        "cpu-plain",
        "cpu-draft-model-k2",
        "cpu-draft-model-k4",
        "cpu-ngram-k2",
        "cpu-ngram-k4",
        "mps-plain",
        "mps-draft-model-k2",
        "mps-draft-model-k4",
        "mps-ngram-k2",
        "mps-ngram-k4",
    ]
    assert Side("cpu", "none", 0).name == "cpu-plain"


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
    with pytest.raises(SpecDecodeUnavailableError, match="mps_unavailable"):
        select_devices(config, require_mps=True, importer=missing)
    with pytest.raises(SpecDecodeError, match="declares no mps") as raised:
        select_devices(
            small_config(), require_mps=True, importer=importer(fake_torch())
        )
    assert not isinstance(raised.value, SpecDecodeUnavailableError)
    with pytest.raises(SpecDecodeUnavailableError, match="torch_not_importable"):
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
    count = len(result.sides)

    assert result.devices == ("cpu",)
    assert count == 5
    assert [(item.side, item.repeat) for item in result.passes] == [
        (index, repeat)
        for repeat in range(config.load.repeats)
        for index in side_order(count, repeat)
    ]
    assert result.warmup_passes == count
    assert result.checked_passes == count * (1 + config.load.repeats)
    assert result.mismatched_passes == 0
    assert result.timer == "time.perf_counter_ns"
    assert result.torch_version == str(torch.__version__)
    assert result.load_before == result.load_after == LOAD
    assert all(item.load_before == LOAD for item in result.passes)


def test_the_run_keeps_one_trace_per_side_and_three_times_per_request(measured):
    config, result = measured
    requests = build_mix(config)

    for side, trace in zip(result.sides, result.traces):
        assert len(trace) == len(requests)
        for request, (drafted, accepted) in zip(requests, trace):
            assert sum(accepted) + len(accepted) == request.output_tokens - 1
            if side.drafter == "none":
                assert set(drafted) <= {0}
    for item in result.passes:
        assert len(item.times) == len(requests)
        for ttft, draft, verify in item.times:
            assert ttft > 0 and verify > 0 and draft >= 0
            if result.sides[item.side].drafter == "none":
                assert draft == 0
    assert result.reference_margin > 0
    assert result.elapsed_ns > sum(sum(map(sum, item.times)) for item in result.passes)


def test_a_run_past_its_budget_stops():
    ticks = itertools.count(start=0, step=10**9)

    with pytest.raises(SpecDecodeError, match="max_runtime_seconds"):
        run_bench(
            small_config(max_runtime_seconds=5),
            clock=lambda: next(ticks),
            load_average=lambda: LOAD,
        )


def test_a_wrong_reference_token_stops_the_run(monkeypatch):
    real = serve_load_engine.reference_outputs

    def shifted(model, requests):
        outputs = real(model, requests)
        first = outputs[0]
        return ((first[0] + 1) % 32, *first[1:]), *outputs[1:]

    monkeypatch.setattr(serve_load_engine, "reference_outputs", shifted)
    monkeypatch.setattr(serve_load_engine, "reference_margin", lambda *_: 1.0)
    with pytest.raises(SpecDecodeError, match="cpu-plain warmup pass: request 0"):
        run_bench(small_config(), load_average=lambda: LOAD)


def test_a_reference_lead_at_zero_stops_the_run_before_any_pass(monkeypatch):
    monkeypatch.setattr(serve_load_engine, "reference_margin", lambda *_: 0.0)

    with pytest.raises(SpecDecodeError, match="above zero"):
        run_bench(small_config(), load_average=lambda: LOAD)


def test_a_drafter_that_changes_its_trace_stops_the_run(monkeypatch):
    real = spec_decode_engine.serve_mix
    calls = itertools.count()

    def drifting(
        target, drafter, requests, draft_tokens, *, clock=time.perf_counter_ns
    ):
        runs = real(target, drafter, requests, draft_tokens, clock=clock)
        if drafter is not None and next(calls) == 1:
            first = runs[0]
            changed = replace(first, drafted=(first.drafted[0] + 1, *first.drafted[1:]))
            return (changed, *runs[1:])
        return runs

    monkeypatch.setattr(spec_decode_engine, "serve_mix", drifting)
    with pytest.raises(SpecDecodeError, match="changed its acceptance trace"):
        run_bench(small_config(warmup=2), load_average=lambda: LOAD)


def test_the_devices_must_start_with_the_cpu():
    with pytest.raises(SpecDecodeError, match="start with cpu"):
        run_bench(small_config(), devices=("mps",))
    with pytest.raises(TypeError):
        run_bench(small_mapping())


@requires_mps
def test_on_mps_the_run_times_both_devices():
    config = parse_config(small_mapping(devices=["cpu", "mps"], repeats=3))

    result = run_bench(config, devices=("cpu", "mps"), load_average=lambda: LOAD)

    assert [side.device for side in result.sides] == ["cpu"] * 5 + ["mps"] * 5
    assert result.checked_passes == 10 * 4
    # Both devices return the reference tokens, and the n-gram drafter
    # reads only those tokens, so its traces agree across devices.
    assert result.traces[3:5] == result.traces[8:10]
