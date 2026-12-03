"""Tests of the Day 87 disaggregated prefill and decode model on declared inputs."""

import dataclasses
import json
import shutil
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import collective_config, triton_tc_config
from ai_journey.inference_cli import load_inference_protocol
from ai_journey.prefix_cache_blocks import PrefixCacheError
from ai_journey.prefix_cache_config import Pair, load_config
from ai_journey.prefix_cache_disagg import (
    build_inputs,
    inputs_mapping,
    load_inputs,
    model_cells,
    read_references,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
CONFIG = load_config(CONFIG_DIR / "day-87-prefix-cache.json")
INPUTS, REFERENCES = load_inputs(CONFIG, CONFIG_DIR)
CELLS = model_cells(INPUTS)


def cell(device, prompt, output):
    for item in CELLS:
        key = (item.device, item.prompt_tokens, item.output_tokens)
        if key == (device, prompt, output):
            return item
    raise AssertionError("no such cell")


def test_the_inputs_come_from_the_day_61_82_and_83_configs_unchanged():
    assert INPUTS.plan == load_inference_protocol(
        CONFIG_DIR / "day-61-inference-plan.json"
    )
    assert INPUTS.devices == triton_tc_config.load_config(
        CONFIG_DIR / "day-82-triton-tc.json"
    )
    assert INPUTS.links == collective_config.load_config(
        CONFIG_DIR / "day-83-collective-model.json"
    )
    assert [(d.key, s.key) for d, s in INPUTS.pairs] == [
        ("a100-sxm4-80gb", "a100-nvswitch-hdr"),
        ("h100-sxm5-80gb", "h100-nvswitch-ndr"),
    ]
    for role in ("model_plan", "devices", "links"):
        assert (
            REFERENCES[role]["sha256"] == CONFIG.disaggregation.reference(role).sha256
        )


def test_one_cell_matches_the_formulas_worked_by_hand():
    # A100, P = 1024, O = 32, D = 16, with the Day 61 7B-class plan.
    n, layers, heads, kv_heads, size = 7 * 10**9, 32, 32, 8, 128
    per_token = 2 * layers * kv_heads * size * 2
    peak, bandwidth = Fraction(312 * 10**12), Fraction(2039 * 10**9)
    prompt, output, streams = 1024, 32, 16
    context = prompt + output // 2
    prefill = 2 * n * prompt + 4 * layers * heads * size * prompt**2
    decode = 2 * n * streams + 4 * layers * streams * heads * size * context
    traffic = n * 2 + streams * context * per_token
    t_p = max(prefill / peak, n * 2 / bandwidth)
    t_d = max(decode / peak, traffic / bandwidth)
    t_c = max(
        (decode + Fraction(streams, output) * prefill) / peak, traffic / bandwidth
    )
    nvlink = Fraction(6, 10**7) + Fraction(prompt * per_token, 300 * 10**9)
    infiniband = Fraction(27, 10**7) + Fraction(prompt * per_token, 25 * 10**9)

    item = cell("a100-sxm4-80gb", prompt, output)
    assert per_token == item.kv_bytes_per_token == 131072
    assert (item.prefill_seconds, item.decode_seconds) == (t_p, t_d)
    assert item.colocated_seconds == t_c
    assert item.interference_removed_seconds == output * (t_c - t_d)
    assert item.link("nvlink").kv_move_seconds == nvlink
    assert item.link("infiniband").kv_move_seconds == infiniband
    assert (
        item.link("infiniband").link_share
        == Fraction(streams, output) * infiniband / t_d
    )
    assert item.prefill_gpus == Fraction(streams, output) * t_p / t_d
    assert round(float(t_c) * 1000, 2) == 24.60 and round(float(t_d) * 1000, 2) == 7.94


def test_prefill_is_bound_by_compute_and_decode_by_memory_in_every_cell():
    assert len(CELLS) == 2 * 3 * 3
    for item in CELLS:
        mapping = item.to_mapping()
        assert mapping["prefill_bound"] == "compute"
        assert mapping["decode_bound"] == "memory"
        assert item.interference_step_seconds >= 0
        assert (
            item.tail_itl_unchunked_seconds
            == item.decode_seconds + item.prefill_seconds
        )


def verdicts(device, link):
    return [
        [cell(device, p, o).link(link).verdict for o in (32, 256, 2048)]
        for p in (1024, 4096, 16384)
    ]


def test_long_prompts_with_short_outputs_favour_disaggregation():
    assert verdicts("a100-sxm4-80gb", "nvlink") == [
        ["disaggregate", "colocate", "colocate"],
        ["disaggregate", "disaggregate", "colocate"],
        ["disaggregate", "disaggregate", "colocate"],
    ]
    assert verdicts("h100-sxm5-80gb", "nvlink") == [
        ["disaggregate", "colocate", "colocate"],
        ["disaggregate", "colocate", "colocate"],
        ["disaggregate", "disaggregate", "colocate"],
    ]
    # One InfiniBand port cannot carry the KV of 16 streams of 16384-token prompts.
    for device in ("a100-sxm4-80gb", "h100-sxm5-80gb"):
        assert verdicts(device, "infiniband")[2][0] == "link-bound"
        assert cell(device, 16384, 32).link("infiniband").link_share > 1


def test_a_longer_output_never_turns_colocate_into_disaggregate():
    order = {"disaggregate": 0, "link-bound": 0, "colocate": 1}
    for device in ("a100-sxm4-80gb", "h100-sxm5-80gb"):
        for link in ("nvlink", "infiniband"):
            for row in verdicts(device, link):
                assert [order[v] for v in row] == sorted(order[v] for v in row)


def test_the_break_even_rate_makes_the_move_cost_exactly_the_interference():
    seen = 0
    for item in CELLS:
        for link in item.links:
            even = link.break_even_bytes_per_second
            if item.interference_removed_seconds == 0:
                assert even is None and link.verdict == "colocate"
                continue
            moved = item.prompt_tokens * item.kv_bytes_per_token
            assert (
                link.latency_seconds + moved / even == item.interference_removed_seconds
            )
            assert link.costs_less == (link.bytes_per_second > even)
            seen += 1
    assert seen > 0


def test_the_inputs_mapping_traces_every_rate_to_its_config():
    pairs = inputs_mapping(INPUTS)["pairs"]

    assert pairs[0]["peak_tflops"]["decimal"] == "312.000000"
    # The H100 bf16 figure is listed with sparsity, so the dense peak is half.
    assert (
        pairs[1]["peak_tflops"]["numerator"],
        pairs[1]["peak_tflops"]["denominator"],
    ) == (1979, 2)
    assert pairs[0]["nvlink_gb_per_second"]["decimal"] == "300.000000"
    assert pairs[1]["infiniband_port_gb_per_second"]["decimal"] == "50.000000"
    assert inputs_mapping(INPUTS)["model_plan"]["kv_budget_bytes"] == 60 * 2**30


def copy_configs(tmp_path):
    for name in (
        "day-61-inference-plan.json",
        "day-82-triton-tc.json",
        "day-83-collective-model.json",
    ):
        shutil.copyfile(CONFIG_DIR / name, tmp_path / name)
    return tmp_path


def test_a_changed_reference_value_fails_its_pinned_digest(tmp_path):
    base = copy_configs(tmp_path)
    path = base / "day-82-triton-tc.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["devices"][0]["memory_bandwidth_gb_per_second"]["value"] = "2040"
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(PrefixCacheError, match="day-82-triton-tc.json changed"):
        read_references(CONFIG.disaggregation, base)
    (base / "day-61-inference-plan.json").unlink()
    with pytest.raises(PrefixCacheError, match="readable regular"):
        read_references(CONFIG.disaggregation, base)


def test_a_layout_change_alone_keeps_the_digest(tmp_path):
    base = copy_configs(tmp_path)
    path = base / "day-83-collective-model.json"
    path.write_text(
        json.dumps(json.loads(path.read_text()), indent=4), encoding="utf-8"
    )

    assert read_references(CONFIG.disaggregation, base) == REFERENCES


def test_build_inputs_refuses_a_gpu_of_another_system_and_an_oversized_batch():
    crossed = dataclasses.replace(
        CONFIG.disaggregation,
        pairs=(Pair("a100-sxm4-80gb", "h100-nvswitch-ndr"),),
    )
    with pytest.raises(PrefixCacheError, match="is not a GPU of h100-nvswitch-ndr"):
        build_inputs(crossed, REFERENCES)
    crowded = dataclasses.replace(CONFIG.disaggregation, decode_streams=64)
    with pytest.raises(PrefixCacheError, match="more than the 64424509440"):
        build_inputs(crowded, REFERENCES)
    unknown = dataclasses.replace(
        CONFIG.disaggregation, pairs=(Pair("b200", "a100-nvswitch-hdr"),)
    )
    with pytest.raises(PrefixCacheError, match="no device 'b200'"):
        build_inputs(unknown, REFERENCES)
    tampered = {**REFERENCES, "links": {**REFERENCES["links"], "sha256": "0" * 64}}
    with pytest.raises(PrefixCacheError, match="links reference"):
        build_inputs(CONFIG.disaggregation, tampered)
