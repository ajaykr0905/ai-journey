"""The Day 61 helpers model the KV bytes and decode work of each batch size."""

from pathlib import Path

import pytest

from ai_journey.serve_load_config import ServeLoadError, load_config
from ai_journey.serve_load_mix import build_mix, closed_loop_schedule
from ai_journey.serve_load_model import batch_model, batch_models

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-87-serve-load.json")
REQUESTS = build_mix(CONFIG)
PARAMETERS = 3_454_464
SCHEDULES = {
    size: closed_loop_schedule(REQUESTS, size, CONFIG.slot_tokens)
    for size in CONFIG.load.batch_sizes
}


def test_the_pinned_model_rows_follow_the_day_61_formulas():
    one, four, sixteen = batch_models(CONFIG, REQUESTS, SCHEDULES, PARAMETERS)

    # 2 tensors * 4 layers * 8 heads * 32 dims * 4 bytes for one token.
    assert one["kv_bytes_per_token"] == 8192
    assert sixteen["kv_allocated_bytes"] == 8192 * 112 * 16
    assert one["decode_step_flops"] == 2 * PARAMETERS + 4 * 4 * 8 * 32 * 112
    assert one["decode_step_bytes"] == 4 * PARAMETERS + 8192 * 112
    assert sixteen["weight_bytes_per_output_token"] == 4 * PARAMETERS / 16
    assert (
        one["decode_flops_per_byte"]
        < four["decode_flops_per_byte"]
        < sixteen["decode_flops_per_byte"]
    )
    assert [row["batch_size"] for row in (one, four, sixteen)] == [1, 4, 16]


@pytest.mark.parametrize("size", [1, 4, 16])
def test_resident_tokens_fit_the_slots_that_the_batch_allocates(size):
    row = batch_model(CONFIG, REQUESTS, SCHEDULES[size], PARAMETERS)

    assert 0 < row["kv_peak_resident_tokens"] <= size * CONFIG.slot_tokens
    assert 0 < row["kv_mean_resident_fraction"] <= 1


def test_the_model_needs_each_schedule_and_a_parameter_count():
    with pytest.raises(ServeLoadError, match="each declared batch size"):
        batch_models(CONFIG, REQUESTS, {1: SCHEDULES[1]}, PARAMETERS)
    with pytest.raises(ServeLoadError, match="batch model"):
        batch_model(CONFIG, REQUESTS, SCHEDULES[1], 0)
    with pytest.raises(TypeError):
        batch_model(CONFIG, REQUESTS, None, PARAMETERS)
