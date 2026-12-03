"""The slot engine returns the tokens of the repository's KV path, batched.

Each test compares the engine with ``transformer_cache.generate_cached``,
one request at a time, token for token. The MPS tests run only where torch
reports an Apple GPU through MPS, and they need the shared timing lock.
"""

import itertools
from pathlib import Path

import pytest
import torch

from ai_journey.serve_load_config import ServeLoadError, load_config
from ai_journey.serve_load_engine import (
    SlotEngine,
    build_model,
    model_config,
    model_on,
    reference_margin,
    reference_outputs,
    run_schedule,
)
from ai_journey.serve_load_mix import LoadRequest, build_mix, closed_loop_schedule
from ai_journey.transformer_lab import DecoderLanguageModel, TransformerConfig
from test_serve_load_config import small_config

ROOT = Path(__file__).resolve().parents[1]
requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="needs an Apple GPU that torch reports through MPS",
)


@pytest.fixture(scope="module")
def small():
    config = small_config()
    model = build_model(config.model)
    requests = build_mix(config)
    return config, model, requests, reference_outputs(model, requests)


def test_the_model_is_a_seeded_draw_that_keeps_the_caller_rng():
    config = small_config()
    before = torch.random.get_rng_state()

    first, second = build_model(config.model), build_model(config.model)

    assert torch.equal(before, torch.random.get_rng_state())
    assert not first.training
    for (name, left), (_, right) in zip(
        first.state_dict().items(), second.state_dict().items(), strict=True
    ):
        assert torch.equal(left, right), name
    assert model_config(config.model).vocab_size == config.model.vocab_size
    assert model_config(config.model).dropout == 0.0


@pytest.mark.parametrize("batch_size", [1, 2, 4, 6])
def test_every_batch_size_returns_the_reference_tokens(small, batch_size):
    config, model, requests, reference = small
    schedule = closed_loop_schedule(requests, batch_size, config.slot_tokens)
    engine = SlotEngine(model, slots=batch_size, slot_tokens=config.slot_tokens)

    run = run_schedule(engine, requests, schedule)

    assert run.outputs == reference
    assert len(run.tick_ns) == len(schedule.ticks)
    assert all(type(value) is int and value > 0 for value in run.tick_ns)


def test_a_reused_engine_and_slot_return_the_same_tokens(small):
    config, model, requests, reference = small
    schedule = closed_loop_schedule(requests, 2, config.slot_tokens)
    engine = SlotEngine(model, slots=2, slot_tokens=config.slot_tokens)

    assert len(set(schedule.slots)) < len(requests)
    for _ in range(3):
        assert run_schedule(engine, requests, schedule).outputs == reference


def test_the_tick_clock_is_read_once_at_the_start_and_once_after_each_tick(small):
    config, model, requests, _ = small
    schedule = closed_loop_schedule(requests, 4, config.slot_tokens)
    engine = SlotEngine(model, slots=4, slot_tokens=config.slot_tokens)
    counter = itertools.count(start=100, step=7)

    run = run_schedule(engine, requests, schedule, clock=lambda: next(counter))

    assert run.tick_ns == (7,) * len(schedule.ticks)
    assert next(counter) == 100 + 7 * (len(schedule.ticks) + 1)


def test_a_ragged_prefill_and_decode_match_one_request_at_a_time(small):
    config, model, _, _ = small
    requests = (
        LoadRequest(0, (3, 1, 4, 1, 5, 9, 2, 6), 4),
        LoadRequest(1, (2, 7), 4),
        LoadRequest(2, (1, 8, 2, 8), 4),
    )
    engine = SlotEngine(model, slots=4, slot_tokens=config.slot_tokens)
    expected = reference_outputs(model, requests)

    first = engine.prefill([3, 0, 2], [request.prompt for request in requests])
    tokens = torch.zeros(4, dtype=torch.long)
    tokens[[3, 0, 2]] = first
    positions = [2, 0, 4, 8]
    produced = [[int(value)] for value in first]
    for _ in range(3):
        tokens = engine.decode(tokens, positions)
        positions = [position + 1 for position in positions]
        for row, slot in enumerate((3, 0, 2)):
            produced[row].append(int(tokens[slot]))

    assert tuple(tuple(row) for row in produced) == expected


def test_the_slots_allocate_keys_and_values_for_every_layer(small):
    config, model, _, _ = small
    engine = SlotEngine(model, slots=4, slot_tokens=config.slot_tokens)
    spec = config.model

    assert engine.kv_bytes == (
        2 * spec.layer_count * 4 * config.slot_tokens * spec.embedding_dim * 4
    )


def test_the_reference_margin_is_a_lead_of_the_chosen_tokens(small):
    _, model, requests, reference = small

    lead = reference_margin(model, requests, reference)
    other = tuple(((output[0] + 1) % 32,) + output[1:] for output in reference)

    assert lead > 0
    assert reference_margin(model, requests, other) < 0


def test_the_engine_refuses_a_model_it_does_not_serve(small):
    config, model, _, _ = small
    training = build_model(config.model).train()
    post = DecoderLanguageModel(
        TransformerConfig(vocab_size=8, block_size=8, normalization_placement="post")
    ).eval()

    with pytest.raises(ServeLoadError, match="evaluation mode"):
        SlotEngine(training, slots=1, slot_tokens=8)
    with pytest.raises(ServeLoadError, match="pre-norm"):
        SlotEngine(post, slots=1, slot_tokens=8)
    with pytest.raises(TypeError):
        SlotEngine(object(), slots=1, slot_tokens=8)
    with pytest.raises(ServeLoadError, match="slots"):
        SlotEngine(model, slots=0, slot_tokens=8)
    with pytest.raises(ServeLoadError, match="slot_tokens"):
        SlotEngine(model, slots=1, slot_tokens=config.model.block_size + 1)


def test_the_steps_refuse_bad_slots_and_positions(small):
    config, model, _, _ = small
    engine = SlotEngine(model, slots=2, slot_tokens=config.slot_tokens)
    tokens = torch.zeros(2, dtype=torch.long)

    with pytest.raises(ServeLoadError, match="distinct slot"):
        engine.prefill([0, 0], [(1, 2), (3,)])
    with pytest.raises(ServeLoadError, match="room"):
        engine.prefill([0], [tuple(range(config.slot_tokens))])
    with pytest.raises(ServeLoadError, match="position"):
        engine.decode(tokens, [0])
    with pytest.raises(ServeLoadError, match="position"):
        engine.decode(tokens, [0, config.slot_tokens])
    with pytest.raises(ServeLoadError, match="one slot for each batch row"):
        run_schedule(
            engine,
            build_mix(config),
            closed_loop_schedule(build_mix(config), 4, config.slot_tokens),
        )


def test_the_pinned_model_returns_the_reference_tokens_for_a_short_mix():
    config = load_config(ROOT / "config/day-87-serve-load.json")
    model = build_model(config.model)
    requests = build_mix(config)[:4]
    schedule = closed_loop_schedule(requests, 4, config.slot_tokens)
    engine = SlotEngine(model, slots=4, slot_tokens=config.slot_tokens)

    assert model.parameter_count == 3_454_464
    assert run_schedule(engine, requests, schedule).outputs == reference_outputs(
        model, requests
    )


@requires_mps
@pytest.mark.parametrize("batch_size", [1, 4])
def test_the_mps_engine_returns_the_cpu_reference_tokens(small, batch_size):
    config, model, requests, reference = small
    on_gpu = model_on(model, "mps")
    schedule = closed_loop_schedule(requests, batch_size, config.slot_tokens)
    engine = SlotEngine(on_gpu, slots=batch_size, slot_tokens=config.slot_tokens)

    assert engine.device.type == "mps"
    assert run_schedule(engine, requests, schedule).outputs == reference
    assert model.token_embedding.weight.device.type == "cpu"
