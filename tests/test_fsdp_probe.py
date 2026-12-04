"""Tests of the real torch FSDP sharding check on CPU with gloo.

The first test starts real worker processes. It is skipped, with the
reason, only when this host cannot run torch FSDP on CPU with gloo.
"""

import copy
import math
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey import fsdp_probe
from ai_journey.fsdp_config import load_config
from ai_journey.fsdp_probe import (
    FsdpProbeError,
    FsdpTorchUnavailableError,
    TorchRunner,
    compare_receipts,
    losses_agree,
    torch_unavailable_reason,
)
from ai_journey.fsdp_shard import expected_rank_record

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"
UNAVAILABLE = torch_unavailable_reason()


@pytest.fixture(scope="module")
def sharding():
    return load_config(CONFIG).sharding


def simulated_receipts(sharding, world):
    """Receipts that a perfect torch run would write, built from the simulator."""

    receipts = []
    for rank in range(world):
        cases = []
        for case in sharding.cases:
            record = expected_rank_record(sharding, case, world, rank)
            layout = [
                unit["sharded_numel"]
                if unit["kind"] == "flat_parameter"
                else [item["sharded_shape"] for item in unit["parameters"]]
                for unit in record["units"]
            ]
            cases.append(
                {**record, "loss": 1.5, "local_loss": 1.5, "grad_layout": layout}
            )
        receipts.append(
            {
                "schema": fsdp_probe.RECEIPT_SCHEMA,
                "rank": rank,
                "world_size": world,
                "backend": "gloo",
                "device": "cpu",
                "torch_version": "2.15.0",
                "cases": cases,
            }
        )
    return receipts


@pytest.mark.skipif(UNAVAILABLE is not None, reason=f"FSDP on CPU: {UNAVAILABLE}")
def test_real_torch_fsdp_on_cpu_gloo_matches_the_simulator(sharding):
    runner = TorchRunner(timeout_seconds=300)
    for world in sharding.world_sizes:
        receipts = runner(CONFIG, world)
        assert {receipt["backend"] for receipt in receipts} == {"gloo"}
        assert {receipt["device"] for receipt in receipts} == {"cpu"}
        rows = compare_receipts(sharding, world, receipts)
        assert len(rows) == world * len(sharding.cases)
        for row in rows:
            assert row["layout_matches"], row
            assert row["loss_matches_local"], row
            assert row["grad_layout_matches"], row


def test_perfect_receipts_match_and_each_tamper_is_named(sharding):
    receipts = simulated_receipts(sharding, 3)
    rows = compare_receipts(sharding, 3, receipts)
    assert all(row["layout_matches"] for row in rows)

    changed = copy.deepcopy(receipts)
    changed[2]["cases"][0]["units"][0]["values"][-1] = 42.0
    row = compare_receipts(sharding, 3, changed)[12]
    assert (row["rank"], row["case"]) == (2, "fsdp1-full-shard")
    assert row["layout_matches"] is False and row["mismatched_fields"] == ["values"]

    changed = copy.deepcopy(receipts)
    changed[0]["cases"][4]["units"][0]["numels_with_padding"][1] = 0
    assert compare_receipts(sharding, 3, changed)[4]["mismatched_fields"] == [
        "numels_with_padding"
    ]

    changed = copy.deepcopy(receipts)
    changed[1]["cases"][5]["loss"] = 1.25
    changed[1]["cases"][5]["grad_layout"][0][0] = [9, 9]
    row = compare_receipts(sharding, 3, changed)[11]
    assert row["loss_matches_local"] is False
    assert row["grad_layout_matches"] is False

    changed = copy.deepcopy(receipts)
    changed[0]["cases"][3]["units"] = changed[0]["cases"][3]["units"][:2]
    assert compare_receipts(sharding, 3, changed)[3]["mismatched_fields"] == ["units"]


def test_incomplete_receipts_are_refused(sharding):
    receipts = simulated_receipts(sharding, 2)
    with pytest.raises(FsdpProbeError, match="every rank"):
        compare_receipts(sharding, 2, receipts[::-1])
    missing = copy.deepcopy(receipts)
    del missing[1]["cases"][2]
    with pytest.raises(FsdpProbeError, match="every declared case"):
        compare_receipts(sharding, 2, missing)
    with pytest.raises(TypeError):
        compare_receipts(object(), 2, receipts)


def test_a_layout_field_matches_only_in_json_type_and_float_bits(sharding):
    """A value that == calls equal but of another JSON type or sign is named."""

    receipts = simulated_receipts(sharding, 3)
    unit = receipts[2]["cases"][0]["units"][0]
    assert unit["values"][-1] == 0.0 and unit["infos"][4] == [True, 0, 9, 12, 20]
    for field, position, value in (
        ("values", -1, -0.0),
        ("values", -1, 0),
        ("infos", 4, [1, 0, 9, 12, 20]),
        ("numels_with_padding", 0, 15.0),
    ):
        changed = copy.deepcopy(receipts)
        changed[2]["cases"][0]["units"][0][field][position] = value
        row = compare_receipts(sharding, 3, changed)[12]
        assert (row["rank"], row["case"]) == (2, "fsdp1-full-shard")
        assert row["layout_matches"] is False
        assert row["mismatched_fields"] == [field]


def test_the_runner_refuses_bad_inputs_before_it_starts_a_process(monkeypatch):
    with pytest.raises(FsdpProbeError, match="declared"):
        TorchRunner(timeout_seconds=10)(CONFIG, 5)
    with pytest.raises(FsdpProbeError, match="timeout"):
        TorchRunner(timeout_seconds=0)
    with pytest.raises(TypeError):
        TorchRunner()(str(CONFIG), 2)
    monkeypatch.setattr(fsdp_probe, "torch_unavailable_reason", lambda: "no gloo")
    with pytest.raises(FsdpTorchUnavailableError, match="no gloo"):
        TorchRunner(timeout_seconds=10)(CONFIG, 2)


def test_a_failed_worker_raises_after_every_child_is_reaped(monkeypatch):
    if UNAVAILABLE is not None:
        pytest.skip(f"FSDP on CPU: {UNAVAILABLE}")
    from ai_journey.ddp_launch import WorkerFailure

    monkeypatch.setattr(sys, "executable", "/usr/bin/false")
    with pytest.raises(WorkerFailure, match="worker failed"):
        TorchRunner(timeout_seconds=30)(CONFIG, 2)


def test_a_stalled_worker_meets_the_deadline(monkeypatch, tmp_path):
    if UNAVAILABLE is not None:
        pytest.skip(f"FSDP on CPU: {UNAVAILABLE}")
    from ai_journey.ddp_launch import WorkerTimeout

    stall = tmp_path / "stall.sh"
    stall.write_text("#!/bin/sh\nexec sleep 30\n")
    stall.chmod(stall.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(sys, "executable", str(stall))
    with pytest.raises(WorkerTimeout, match="deadline"):
        TorchRunner(timeout_seconds=1)(CONFIG, 2)


def test_losses_agree_within_the_stated_tolerance():
    assert losses_agree(3.224581241607666, 3.224581241607666)
    assert losses_agree(3.2245812, 3.2245812 * (1 + 1e-7))
    assert not losses_agree(3.2245812, 3.2245812 * (1 + 1e-4))
    assert not losses_agree(math.nan, math.nan)
    assert not losses_agree(True, 1.0)
    assert not losses_agree(None, 1.0)
    assert not losses_agree(10**400, 1.0)
    assert not losses_agree(1.0, -(10**400))


def test_a_receipt_that_is_not_an_object_is_refused(sharding):
    receipts = simulated_receipts(sharding, 2)
    receipts[1] = ["not", "a", "receipt"]
    with pytest.raises(FsdpProbeError, match="every rank"):
        compare_receipts(sharding, 2, receipts)


def test_the_report_side_imports_no_torch():
    """Only the runner and the workers import torch; the rest runs without it."""

    code = (
        "import sys\n"
        "import ai_journey.fsdp_cli, ai_journey.fsdp_report, ai_journey.fsdp_verify\n"
        "print(sorted(name for name in ('torch', 'triton') if name in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == "[]"


def test_a_grad_layout_of_another_json_type_does_not_match(sharding):
    receipts = simulated_receipts(sharding, 2)
    assert receipts[0]["cases"][0]["grad_layout"] == [26]
    receipts[0]["cases"][0]["grad_layout"] = [26.0]
    row = compare_receipts(sharding, 2, receipts)[0]
    assert row["layout_matches"] is True
    assert row["grad_layout_matches"] is False


def test_the_runner_names_a_missing_torch_before_it_imports_the_ddp_helpers():
    """Without torch, the runner raises FsdpTorchUnavailableError, not an ImportError."""

    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from pathlib import Path\n"
        "from ai_journey.fsdp_probe import FsdpTorchUnavailableError, TorchRunner\n"
        "try:\n"
        f"    TorchRunner(timeout_seconds=10)(Path({str(CONFIG)!r}), 2)\n"
        "except FsdpTorchUnavailableError as error:\n"
        "    print(f'unavailable: {error}')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert result.stdout.strip() == "unavailable: torch is not installed"
