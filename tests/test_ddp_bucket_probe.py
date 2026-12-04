"""Real DDP on CPU with gloo builds exactly the layouts that the simulator predicts.

Two gloo ranks wrap each of the three check models for every declared cap,
with and without ``find_unused_parameters``, and read the buckets from the
reducer and from the logger. Every case must match the simulator exactly.
The run takes about 20 seconds on a loaded laptop.
"""

import copy
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("torch.distributed")

from ai_journey.ddp_bucket_check import CHECKS, compare_case, compare_cases  # noqa: E402
from ai_journey.ddp_bucket_config import load_config  # noqa: E402
from ai_journey.ddp_bucket_launch import launch_ranks  # noqa: E402
from ai_journey.ddp_bucket_models import parameter_specs  # noqa: E402
from ai_journey.ddp_bucket_probe import run_layout_check  # noqa: E402
from ai_journey.ddp_bucket_sim import MIB, DdpBucketError  # noqa: E402
from ai_journey.ddp_launch import WorkerFailure, WorkerTimeout  # noqa: E402
from ai_journey.memory_access_plan import canonical_json_bytes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-84-ddp-bucketing.json")


@pytest.fixture(scope="module")
def observed():
    return run_layout_check(CONFIG)


def case_of(observed, model, cap, search):
    return next(
        case
        for case in observed["cases"]
        if (case["model"], case["bucket_cap_mb"], case["find_unused_parameters"])
        == (model, cap, search)
    )


def test_every_case_matches_the_simulator_exactly(observed):
    comparisons, summary = compare_cases(observed["cases"], CONFIG)
    assert summary["cases"] == summary["exact_cases"] == 3 * 5 * 2
    assert all(all(item["checks"][name] for name in CHECKS) for item in comparisons)
    # Autograd readies a LayerNorm weight before its bias, so the GPT-2 order
    # is not the reverse registration order, and the textbook rule misses the
    # five rebuilt GPT-2 layouts while the observed order predicts them.
    assert summary["ready_order_not_reverse_registration"] == ["gpt2"]
    assert summary["textbook_final_mismatches"] == 5


def test_the_readings_show_the_rules_that_the_guide_explains(observed):
    names = [spec.name for spec in parameter_specs("gpt2", CONFIG.model)]
    ready = case_of(observed, "gpt2", None, False)["autograd_ready_order"]
    assert [names[index] for index in ready[:4]] == [
        "ln_f.weight",
        "ln_f.bias",
        "h.3.mlp.c_proj.bias",
        "h.3.mlp.c_proj.weight",
    ]
    default = case_of(observed, "gpt2", None, False)
    # The default first bucket closes at the first tensor that reaches 1 MiB,
    # here a 2.25 MiB weight, and the next one runs to the 25 MiB cap.
    assert [bucket["size_bytes"] for bucket in default["final"]] == [
        2363904,
        28836864 - 2363904,
    ]
    explicit = case_of(observed, "gpt2", 25, False)
    assert explicit["final"][0]["size_bytes"] > 25 * MIB
    assert default["logged"]["bucket_cap_bytes"] == 25 * MIB
    assert len(default["construction"]) == 1
    mixed = case_of(observed, "mixed", 5, False)
    assert [bucket["dtype"] for bucket in mixed["final"]] == ["float32", "float64"]
    assert mixed["final"][0]["parameters"] == [5, 4, 1, 0]
    assert case_of(observed, "mlp", 1, True)["final"][-1]["parameters"] == [0]
    assert case_of(observed, "mlp", 1, True)["logged"]["has_rebuilt_buckets"] is False


def test_a_changed_reading_is_no_longer_exact(observed):
    case = case_of(observed, "mlp", 1, False)
    assert compare_case(case, CONFIG)["exact"]
    edits = {
        "final_matches": lambda value: value["final"][0]["parameters"].reverse(),
        "construction_matches": lambda value: value["construction_logged_sizes"].append(
            1
        ),
        "ready_orders_agree": lambda value: value["logged"]["ready_order"].reverse(),
        "logger_matches": lambda value: value["logged"].update(
            bucket_cap_bytes=25 * MIB
        ),
    }
    for check, edit in edits.items():
        changed = copy.deepcopy(case)
        edit(changed)
        result = compare_case(changed, CONFIG)
        assert not result["exact"] and not result["checks"][check], check
    changed = copy.deepcopy(case)
    changed["parameters"][0]["name"] = "renamed.weight"
    assert not compare_case(changed, CONFIG)["checks"]["parameters_are_analytic"]
    # Python's == takes 1048576.0 for 1048576, but a changed JSON type is a
    # changed reading.
    logged = case["logged"]
    for field, value in (
        ("bucket_cap_bytes", float(logged["bucket_cap_bytes"])),
        ("bucket_sizes", [float(size) for size in logged["bucket_sizes"]]),
        (
            "rebuilt_bucket_sizes",
            [float(size) for size in logged["rebuilt_bucket_sizes"]],
        ),
    ):
        changed = copy.deepcopy(case)
        changed["logged"][field] = value
        assert not compare_case(changed, CONFIG)["checks"]["logger_matches"], field
    for edit in (
        lambda value: value["final"][1].update(index=True),
        lambda value: value["parameters"][0].update(nbytes=1048576.0),
    ):
        changed = copy.deepcopy(case)
        edit(changed)
        with pytest.raises(DdpBucketError):
            compare_case(changed, CONFIG)
    with pytest.raises(DdpBucketError):
        compare_case({**case, "extra": 1}, CONFIG)
    with pytest.raises(DdpBucketError):
        compare_case({**case, "bucket_cap_mb": 7}, CONFIG)
    with pytest.raises(DdpBucketError, match="plan order"):
        compare_cases(list(reversed(observed["cases"])), CONFIG)
    broken = copy.deepcopy(observed["cases"])
    broken[0]["final"][0]["size_bytes"] += 4
    with pytest.raises(DdpBucketError, match="differs from the simulator"):
        compare_cases(broken, CONFIG)


def test_a_failed_or_late_rank_stops_every_rank(monkeypatch):
    owned = []
    real_popen = subprocess.Popen

    def tracked(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        owned.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", tracked)
    monkeypatch.setenv("DDP_SET_LAST_BUCKET_CAP", "1")
    arguments = ["--config-json", "{}"]
    with pytest.raises(WorkerFailure, match="DDP_SET_LAST_BUCKET_CAP"):
        launch_ranks(
            "ai_journey.ddp_bucket_probe",
            arguments,
            world_size=2,
            timeout_seconds=60,
        )
    monkeypatch.delenv("DDP_SET_LAST_BUCKET_CAP")
    # A valid plan takes many seconds, so one second always expires first.
    planned = canonical_json_bytes(CONFIG.to_mapping()).decode("ascii")
    with pytest.raises(WorkerTimeout):
        launch_ranks(
            "ai_journey.ddp_bucket_probe",
            ["--config-json", planned],
            world_size=2,
            timeout_seconds=1,
        )
    assert len(owned) == 4 and all(process.poll() is not None for process in owned)
    with pytest.raises(DdpBucketError):
        launch_ranks("ai_journey.ddp_worker", [], world_size=1, timeout_seconds=1)
