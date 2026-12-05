"""Tests of the speculative decoding cost model on declared A100 and H100 inputs."""

import dataclasses
import json
import shutil
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import triton_tc_config
from ai_journey.inference_cli import load_inference_protocol
from ai_journey.prefix_cache_config import load_config as load_day87_config
from ai_journey.prefix_cache_disagg import load_inputs as load_day87_inputs
from ai_journey.prefix_cache_disagg import model_cells
from ai_journey.spec_theory_acceptance import tokens_per_step, walltime_gain
from ai_journey.spec_theory_config import DraftModel, SpecTheoryError, load_config
from ai_journey.spec_theory_cost import (
    build_inputs,
    cost_mapping,
    cost_rows,
    draft_shape,
    inputs_mapping,
    load_inputs,
    read_references,
    step_time,
    summary_mapping,
    target_shape,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
CONFIG = load_config(CONFIG_DIR / "day-88-spec-theory.json")
INPUTS, REFERENCES = load_inputs(CONFIG.cost, CONFIG_DIR)
ROWS = cost_rows(INPUTS)


def row(device, context, size):
    for item in ROWS:
        if (item.device, item.context_tokens, item.batch_size) == (
            device,
            context,
            size,
        ):
            return item
    raise AssertionError("no such row")


def test_the_inputs_come_from_the_day_61_and_82_configs_unchanged():
    assert INPUTS.plan == load_inference_protocol(
        CONFIG_DIR / "day-61-inference-plan.json"
    )
    assert INPUTS.devices == triton_tc_config.load_config(
        CONFIG_DIR / "day-82-triton-tc.json"
    )
    mapping = inputs_mapping(INPUTS)
    assert mapping["model_plan"]["kv_budget_bytes"] == 60 * 2**30
    assert mapping["model_plan"]["kv_bytes_per_token"] == 131072
    assert mapping["draft"]["kv_bytes_per_token"] == 32768
    assert mapping["draft"]["status"] == "lab_choice"
    assert [item["peak_tflops"]["decimal"] for item in mapping["devices"]] == [
        "312.000000",
        "989.500000",
    ]


def test_the_decode_step_is_the_day_87_decode_step():
    # Day 87 runs 16 streams at P + O // 2 = 1024 + 1024 = 2048 context tokens.
    day87 = load_day87_config(CONFIG_DIR / "day-87-prefix-cache.json")
    inputs, _ = load_day87_inputs(day87, CONFIG_DIR)
    cells = {
        cell.device: cell
        for cell in model_cells(inputs)
        if (cell.prompt_tokens, cell.output_tokens) == (1024, 2048)
    }

    for device in ("a100-sxm4-80gb", "h100-sxm5-80gb"):
        ours = row(device, 2048, 16).decode
        assert ours.seconds == cells[device].decode_seconds
        assert ours.compute_seconds == cells[device].decode_compute_seconds


def test_one_row_matches_the_formulas_worked_by_hand():
    item = row("a100-sxm4-80gb", 256, 1)
    peak, bandwidth = Fraction(312 * 10**12), Fraction(2039 * 10**9)
    decode_bytes = 7 * 10**9 * 2 + 256 * 131072
    draft_bytes = 10**9 * 2 + 256 * 32768

    assert item.decode.memory_seconds == decode_bytes / bandwidth
    assert item.decode.bound == "memory"
    assert item.draft.seconds == draft_bytes / bandwidth
    assert item.cost_ratio == Fraction(draft_bytes, decode_bytes)
    verify_flops = 2 * 7 * 10**9 * 6 + 4 * 32 * 6 * 32 * 128 * 256
    best = item.choice(Fraction(4, 5))
    assert best.draft_tokens == 5
    assert best.verify.compute_seconds == verify_flops / peak
    assert best.verify.seconds == item.decode.seconds


def test_batch_one_is_theorem_3_8_with_c_from_the_roofline():
    for item in ROWS:
        if item.batch_size != 1:
            continue
        for choice in item.choices:
            assert choice.verify.seconds == item.decode.seconds
            assert choice.gain == choice.theorem_gain
            assert choice.gain == walltime_gain(
                choice.draft_tokens, choice.alpha, item.cost_ratio
            )


def test_the_verify_ratio_never_drops_below_one_and_the_best_k_is_exhaustive():
    target = target_shape(INPUTS.plan)
    for item in ROWS:
        for choice in item.choices:
            if choice.verify is None:
                continue
            assert choice.verify.seconds >= item.decode.seconds
            assert choice.gain <= choice.theorem_gain
            device = triton_tc_config.load_config(
                CONFIG_DIR / "day-82-triton-tc.json"
            ).devices[0 if item.device.startswith("a100") else 1]
            limits = {
                "peak": device.path("bf16").dense_tflops * 10**12,
                "bandwidth": device.bandwidth_gbps * 10**9,
            }
            gains = []
            for k in range(1, 25):
                verify = step_time(
                    target,
                    context=item.context_tokens,
                    sequences=item.batch_size,
                    tokens=k + 1,
                    **limits,
                )
                gains.append(
                    tokens_per_step(k, choice.alpha)
                    / (k * item.cost_ratio + verify.seconds / item.decode.seconds)
                )
            assert max(gains) == choice.gain
            assert gains.index(choice.gain) + 1 == choice.draft_tokens


def test_short_contexts_stop_paying_when_decode_turns_compute_bound():
    summary = {
        (item["device"], item["context_tokens"], item["alpha"]["decimal"]): item
        for item in cost_mapping(CONFIG.cost, REFERENCES)["summary"]
    }

    a100 = summary[("a100-sxm4-80gb", 256, "0.800000")]
    assert a100["largest_paying_batch"] == 128
    assert a100["first_batch_where_it_stops"] == 256
    assert a100["first_compute_bound_decode_batch"] == 256
    h100 = summary[("h100-sxm5-80gb", 256, "0.600000")]
    assert h100["first_batch_where_it_stops"] == 512
    assert h100["first_compute_bound_decode_batch"] == 1024
    # Long contexts keep decode memory-bound: the KV budget stops the batch first.
    for device in ("a100-sxm4-80gb", "h100-sxm5-80gb"):
        for alpha in ("0.600000", "0.800000"):
            long = summary[(device, 2048, alpha)]
            assert long["first_batch_where_it_stops"] is None
            assert long["first_compute_bound_decode_batch"] is None
            assert long["first_batch_that_does_not_fit"] == 256
            assert long["largest_paying_batch"] == 128


def test_the_day_61_plan_point_loses_where_a_shorter_draft_still_pays():
    item = row("a100-sxm4-80gb", 256, 128)

    assert (item.plan.draft_tokens, item.plan.alpha) == (4, Fraction(4, 5))
    assert item.plan.gain < 1 and item.plan.verdict == "decode"
    best = item.choice(Fraction(4, 5))
    assert (best.draft_tokens, best.verdict) == (1, "speculate")
    assert best.gain > 1


def test_a_batch_that_does_not_fit_has_no_choice():
    item = row("h100-sxm5-80gb", 2048, 256)

    assert item.baseline_fits is False
    assert 256 * 2049 * 131072 > INPUTS.plan.device_budget.kv_bytes
    assert all(choice.verdict == "does-not-fit" for choice in item.choices)
    assert all(choice.draft_tokens == 0 for choice in item.choices)


def test_a_k_counts_only_when_its_tokens_fit_the_day_61_context():
    # The Day 61 admission rule and the Day 87 model refuse a sequence that is
    # longer than the 32768-token context of the plan.
    limit = INPUTS.plan.context_tokens
    assert limit == 32768

    near = dataclasses.replace(
        CONFIG.cost, context_tokens=(limit - 3, limit - 1), batch_sizes=(1,)
    )
    rows = cost_rows(build_inputs(near, REFERENCES))
    assert [(item.device, item.context_tokens) for item in rows] == [
        (device, context)
        for device in ("a100-sxm4-80gb", "h100-sxm5-80gb")
        for context in (limit - 3, limit - 1)
    ]
    for room, edge in (rows[:2], rows[2:]):
        # At limit - 3 tokens, k = 2 fills the context: k = 4 is out.
        assert room.baseline_fits is True
        assert room.choice(Fraction(4, 5)).draft_tokens == 2
        assert room.choice(Fraction(4, 5)).verdict == "speculate"
        assert (room.plan.fits, room.plan.verdict) == (False, "does-not-fit")
        # At limit - 1 tokens, the decode step fills the context: no k fits.
        assert edge.baseline_fits is True
        for choice in edge.choices:
            assert (choice.draft_tokens, choice.fits, choice.verdict) == (
                0,
                False,
                "does-not-fit",
            )
        assert (edge.plan.fits, edge.plan.verdict) == (False, "does-not-fit")

    beyond = dataclasses.replace(CONFIG.cost, context_tokens=(limit,))
    with pytest.raises(SpecTheoryError, match="32768-token context"):
        build_inputs(beyond, REFERENCES)
    assert inputs_mapping(INPUTS)["model_plan"]["context_tokens"] == limit


def test_a_batch_with_no_room_for_a_guess_gets_does_not_fit_and_no_gain_stop():
    # At 2048 tokens, plain decoding fits up to batch 239. The draft weights
    # and the KV of both models let k = 1 fit only up to batch 185. A batch
    # between them gets one verdict for each choice and for the plan point,
    # and the summary does not count it as a stop of the gain.
    budget = INPUTS.plan.device_budget.kv_bytes
    assert 239 * 2049 * 131072 <= budget < 240 * 2049 * 131072
    room = budget - 2 * 10**9
    assert 185 * 2050 * (131072 + 32768) <= room < 186 * 2050 * (131072 + 32768)
    spec = dataclasses.replace(
        CONFIG.cost, context_tokens=(2048,), batch_sizes=(185, 186, 239, 240)
    )
    rows = cost_rows(build_inputs(spec, REFERENCES))

    assert len(rows) == 8
    for item in rows:
        assert item.baseline_fits is (item.batch_size <= 239)
        if item.batch_size == 185:
            assert all(choice.verdict == "speculate" for choice in item.choices)
            continue
        for choice in item.choices:
            assert (choice.draft_tokens, choice.fits, choice.verdict) == (
                0,
                False,
                "does-not-fit",
            )
        assert (item.plan.fits, item.plan.verdict) == (False, "does-not-fit")
    for entry in summary_mapping(rows, spec):
        assert entry["largest_paying_batch"] == 185
        assert entry["first_batch_where_it_stops"] is None
        assert entry["first_batch_that_does_not_fit"] == 240


def test_a_draft_slower_than_the_target_never_pays_and_does_not_stop_the_build():
    # Theorem 3.8 holds for any c > 0. A draft with more weights than the
    # target has c > 1 at a small batch, so no k pays there.
    slow = dataclasses.replace(
        CONFIG.cost, draft=DraftModel("slow-draft", 8 * 10**9, 16, 32, 8, 64)
    )
    rows = cost_rows(build_inputs(slow, REFERENCES))

    slower = [item for item in rows if item.cost_ratio > 1]
    assert slower and all(item.baseline_fits for item in slower)
    for item in slower:
        assert all(choice.verdict == "decode" for choice in item.choices)
        assert item.plan.gain < 1 and item.plan.verdict == "decode"
        assert item.plan.theorem_gain == walltime_gain(
            4, Fraction(4, 5), item.cost_ratio
        )


def copy_configs(tmp_path):
    for name in ("day-61-inference-plan.json", "day-82-triton-tc.json"):
        shutil.copyfile(CONFIG_DIR / name, tmp_path / name)
    return tmp_path


def test_a_changed_reference_value_fails_its_pinned_digest(tmp_path):
    base = copy_configs(tmp_path)
    path = base / "day-82-triton-tc.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["devices"][1]["memory_bandwidth_gb_per_second"]["value"] = "3360"
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(SpecTheoryError, match="day-82-triton-tc.json changed"):
        read_references(CONFIG.cost, base)
    (base / "day-61-inference-plan.json").unlink()
    with pytest.raises(SpecTheoryError, match="readable regular"):
        read_references(CONFIG.cost, base)


def test_build_inputs_refuses_a_bad_reference_or_a_draft_with_no_room():
    tampered = {**REFERENCES, "devices": {**REFERENCES["devices"], "sha256": "0" * 64}}
    with pytest.raises(SpecTheoryError, match="devices reference"):
        build_inputs(CONFIG.cost, tampered)
    huge = dataclasses.replace(
        CONFIG.cost,
        draft=DraftModel("huge-draft", 40 * 10**9, 16, 32, 8, 64),
    )
    with pytest.raises(SpecTheoryError, match="no KV room"):
        build_inputs(huge, REFERENCES)
    with pytest.raises(SpecTheoryError, match="CostInputs"):
        cost_rows(CONFIG.cost)
    assert draft_shape(CONFIG.cost.draft, 2).weight_bytes == 2 * 10**9
