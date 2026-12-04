"""A tiny real scaling sweep on gloo ranks, and the launch checks around it.

``tiny_config`` keeps the shipped plan but shrinks the model, the sweep and
the steps so that two real launches per round finish in seconds. Its
timings are real but say nothing about the Day 84 model. tiny_sweep and
tiny_check run once per test process, so the report, verifier and CLI
tests reuse the same real readings; callers must copy before they edit.
"""

import copy
import functools
from pathlib import Path

import pytest

from ai_journey.ddp_bucket_analysis import SERIES
from ai_journey.ddp_bucket_config import (
    config_from_mapping,
    load_config,
    planned_configurations,
    planned_world_order,
    rows_per_rank,
)
from ai_journey.ddp_bucket_models import parameter_specs
from ai_journey.ddp_bucket_sim import DdpBucketError

ROOT = Path(__file__).resolve().parents[1]


def tiny_config(**sections):
    payload = load_config(ROOT / "config/day-84-ddp-bucketing.json").to_mapping()
    payload["name"] = "day-84-tiny"
    payload["model"].update(
        context_length=8, embedding_dim=64, head_count=2, layer_count=2
    )
    payload["check"].update(bucket_caps_mb=[None, 1], max_runtime_seconds=60)
    payload["scaling"].update(
        world_sizes=[1, 2],
        bucket_caps_mb=[1, 25],
        strong_global_batch=4,
        weak_per_rank_batch=2,
        sequence_length=8,
        timed_steps=2,
        rounds=2,
        allreduce_repeats=2,
        max_runtime_seconds=120,
    )
    payload["correctness"].update(world_sizes=[1, 2], steps=2, global_batch=4)
    for name, values in sections.items():
        payload[name].update(values)
    return config_from_mapping(payload)


def test_rotations_spread_every_point_over_the_rounds():
    config = load_config(ROOT / "config/day-84-ddp-bucketing.json")
    first = planned_configurations(config, 0)
    assert first[:2] == [("strong", 1), ("strong", 5)] and len(first) == 8
    assert planned_configurations(config, 1) == first[1:] + first[:1]
    assert planned_world_order(config, 0) == [1, 2, 4]
    assert planned_world_order(config, 2) == [4, 1, 2]
    assert [rows_per_rank(config, "strong", world) for world in (1, 2, 4)] == [
        16,
        8,
        4,
    ]
    assert {rows_per_rank(config, "weak", world) for world in (1, 2, 4)} == {4}
    with pytest.raises(ValueError):
        rows_per_rank(config, "mixed", 2)


def test_rank_rows_partition_each_global_batch():
    pytest.importorskip("torch")
    import torch

    from ai_journey.ddp_bucket_steps import global_tokens, rank_tokens
    from ai_journey.ddp_contracts import Topology

    config = tiny_config()
    tokens = global_tokens(config.model, seed=84, step=3, rows=8, length=8)
    assert torch.equal(
        tokens, global_tokens(config.model, seed=84, step=3, rows=8, length=8)
    )
    pieces = [
        rank_tokens(tokens, Topology(rank, 4), seed=84, step=3)[0] for rank in range(4)
    ]
    rows = sorted(tuple(row.tolist()) for piece in pieces for row in piece)
    assert rows == sorted(tuple(row.tolist()) for row in tokens[:, :-1])
    with pytest.raises(ValueError):
        rank_tokens(tokens[:6], Topology(0, 4), seed=84, step=3)


def test_a_timed_point_broadcasts_no_module_buffers(tmp_path, monkeypatch):
    """DDP broadcasts its module buffers in a forward that follows a synced one.

    The gpt2 causal masks are buffers, so with the default every local step
    under no_sync would hold that collective. The timed wrapper turns it off.
    """

    pytest.importorskip("torch.distributed")
    from torch.nn.parallel import DistributedDataParallel

    from ai_journey.ddp_bucket_models import build_model
    from ai_journey.ddp_bucket_timing import time_configuration
    from ai_journey.ddp_contracts import Topology
    from ai_journey.ddp_runtime import process_group

    synced = []
    sync = DistributedDataParallel._sync_buffers
    monkeypatch.setattr(
        DistributedDataParallel,
        "_sync_buffers",
        lambda self: synced.append(self.require_backward_grad_sync) or sync(self),
    )
    config = tiny_config()
    base = build_model("gpt2", config.model, seed=config.seed)
    assert len(list(base.buffers())) == config.model.layer_count
    topology = Topology(0, 1)
    with process_group(topology, rendezvous=(tmp_path / "rendezvous").as_uri()):
        point = time_configuration(base, config, topology, mode="strong", cap=1)
    assert len(point["local_backward_ns"]) == config.scaling.timed_steps
    assert synced == []


@functools.cache
def tiny_sweep():
    from ai_journey.ddp_bucket_worker import run_scaling

    loads = iter([(1.0, 2.0, 3.0), (1.5, 2.0, 3.0)] * 8)
    return run_scaling(tiny_config(), load_average=lambda: next(loads))


@functools.cache
def tiny_check():
    from ai_journey.ddp_bucket_probe import run_layout_check

    return run_layout_check(tiny_config())


@pytest.fixture(scope="module")
def launches():
    pytest.importorskip("torch.distributed")
    return copy.deepcopy(tiny_sweep())


def test_a_tiny_sweep_records_every_planned_sample(launches):
    config = tiny_config()
    assert [(item["round"], item["world_size"]) for item in launches] == [
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 1),
    ]
    assert launches[0]["load_average_before"] == [1.0, 2.0, 3.0]
    assert launches[0]["load_average_after"] == [1.5, 2.0, 3.0]
    gradient = sum(spec.nbytes for spec in parameter_specs("gpt2", config.model))
    for launch in launches:
        assert len(launch["ranks"]) == launch["world_size"]
        for output in launch["ranks"]:
            assert output["gradient_bytes"] == gradient
            assert len(output["allreduce_full_ns"]) == 2
            points = output["configurations"]
            assert [(point["mode"], point["bucket_cap_mb"]) for point in points] == (
                planned_configurations(config, launch["round"])
            )
            for point in points:
                assert sum(point["bucket_bytes"]) == gradient
                for name in (*SERIES, "allreduce_buckets_ns"):
                    assert len(point[name]) == 2
                    assert all(
                        type(value) is int and value > 0 for value in point[name]
                    )
                expected = 4 // launch["world_size"] if point["mode"] == "strong" else 2
                assert point["rows_per_rank"] == expected


def test_round_zero_checks_ddp_against_one_process(launches):
    config = tiny_config()
    records = [launch["correctness"] for launch in launches]
    assert records[2:] == [None, None]
    assert [record["world_size"] for record in records[:2]] == [1, 2]
    for record in records[:2]:
        # Shuffled rows sum in another order, so even one rank is not bit
        # equal to the plain copy; the declared bound must still hold.
        assert 0.0 <= record["max_abs_error"] <= config.correctness.max_abs_error
        assert record["max_abs_update"] > 1000 * config.correctness.max_abs_error
    # The plain reference does not depend on the world size.
    assert records[0]["reference_sha256"] == records[1]["reference_sha256"]
    assert records[0]["initial_sha256"] == records[1]["initial_sha256"]
    assert all(output["correctness"] == records[1] for output in launches[1]["ranks"])


def test_a_launch_that_differs_from_the_plan_is_refused(launches):
    from ai_journey.ddp_bucket_worker import _check_launch

    config = tiny_config()
    launch = launches[1]
    assert _check_launch(config, launch["ranks"], 2, 0) == launch["correctness"]
    edits = (
        lambda ranks: ranks[1].update(rank=0),
        lambda ranks: ranks[0].update(round=1),
        lambda ranks: ranks[0].update(torch_threads=4),
        lambda ranks: ranks[0].update(gradient_bytes=4),
        lambda ranks: ranks[0]["configurations"].reverse(),
        lambda ranks: ranks[1]["configurations"][0]["bucket_bytes"].append(4),
        lambda ranks: ranks[1]["correctness"].update(ddp_sha256="0" * 64),
        lambda ranks: [rank.update(correctness=None) for rank in ranks],
    )
    for edit in edits:
        ranks = copy.deepcopy(launch["ranks"])
        edit(ranks)
        with pytest.raises(DdpBucketError):
            _check_launch(config, ranks, 2, 0)
    later = copy.deepcopy(launches[2]["ranks"])
    for output in later:
        output["correctness"] = launch["correctness"]
    with pytest.raises(DdpBucketError, match="outside the plan"):
        _check_launch(config, later, 2, 1)
