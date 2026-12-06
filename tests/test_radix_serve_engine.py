"""Reused prefix KV gives the tokens of the repository's KV path, token for token.

Each test compares a pass with ``transformer_cache.generate_cached`` run one
request at a time with no reuse, through the Day 87 reference helper. The
MPS tests run only where torch reports an Apple GPU through MPS, and they
need the shared timing lock.
"""

import gc

import pytest
import torch

from ai_journey.radix_serve_config import MODES, RadixServeError
from ai_journey.radix_serve_engine import RadixSlotEngine, TensorPayloads, run_pass
from ai_journey.radix_serve_schedule import plan_pass
from ai_journey.radix_serve_tree import RadixTree
from ai_journey.radix_serve_workload import build_workloads
from ai_journey.serve_load_engine import (
    SlotEngine,
    build_model,
    model_on,
    reference_outputs,
)
from test_radix_serve_config import small_config

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="needs an Apple GPU that torch reports through MPS",
)


@pytest.fixture(scope="module")
def small():
    config = small_config()
    model = build_model(config.model)

    def respond(request):
        return reference_outputs(model, (request.load_request(),))[0]

    return config, model, build_workloads(config, respond)


def check_pass(run, workload, mode, batch, capacity):
    plan = plan_pass(workload, batch, mode, capacity)
    assert run.outputs == workload.outputs
    assert run.admitted == tuple(tick.admitted for tick in plan.schedule.ticks)
    assert run.hit_tokens == plan.hit_tokens
    assert run.tick_cached_tokens == plan.tick_cached_tokens
    assert run.evicted_tokens == plan.evicted_tokens
    assert len(run.tick_ns) == len(plan.schedule.ticks)
    assert all(type(value) is int and value > 0 for value in run.tick_ns)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("batch", [1, 2, 3])
def test_every_mode_returns_the_reference_tokens_on_the_cpu(small, mode, batch):
    config, model, workloads = small
    engine = RadixSlotEngine(model, slots=batch, slot_tokens=config.slot_tokens)

    for workload in workloads:
        run = run_pass(engine, workload, mode, config.cache.capacity_tokens)
        check_pass(run, workload, mode, batch, config.cache.capacity_tokens)


def test_reuse_saves_prefill_tokens_and_still_matches(small):
    config, model, workloads = small
    engine = RadixSlotEngine(model, slots=2, slot_tokens=config.slot_tokens)
    shared = workloads[0]

    run = run_pass(engine, shared, "reuse-fcfs", config.cache.capacity_tokens)

    assert run.outputs == shared.outputs
    assert sum(run.hit_tokens) >= 12 * (len(shared.requests) - 2)


def test_the_model_embeds_only_the_uncached_suffix_of_each_prompt(small, monkeypatch):
    """Count the tokens that reach the model in each prefill of a pass.

    A prefill embeds one padded grid of the admitted prompts. Its width is the
    longest uncached suffix, so no cached prefix token runs through the model.
    """

    config, model, workloads = small
    capacity = config.cache.capacity_tokens
    engine = RadixSlotEngine(model, slots=2, slot_tokens=config.slot_tokens)
    grids, suffixes = [], []
    prefill_from = engine.prefill_from

    def counted(slots, prompts, starts):
        suffixes.append([len(prompt) - start for prompt, start in zip(prompts, starts)])
        return prefill_from(slots, prompts, starts)

    def record(module, inputs, output):
        # A decode step embeds one token for each slot, a 1-D tensor.
        if inputs[0].dim() == 2:
            grids.append(tuple(inputs[0].shape))

    monkeypatch.setattr(engine, "prefill_from", counted)
    handle = model.token_embedding.register_forward_hook(record)
    try:
        for workload in workloads:
            for mode in MODES:
                grids.clear()
                suffixes.clear()
                run = run_pass(engine, workload, mode, capacity)
                plan = plan_pass(workload, 2, mode, capacity).to_mapping()
                computed = sum(sum(sizes) for sizes in suffixes)

                assert run.outputs == workload.outputs
                assert grids == [(len(sizes), max(sizes)) for sizes in suffixes]
                assert computed == plan["computed_prefill_tokens"]
                assert computed + plan["hit_tokens"] == workload.prompt_tokens
                if mode != "no-reuse" and workload.name != "control":
                    assert computed < workload.prompt_tokens
    finally:
        handle.remove()


def test_a_full_prefill_gives_the_first_tokens_of_the_day_87_engine(small):
    config, model, workloads = small
    prompts = [request.prompt for request in workloads[3].requests[:3]]
    old = SlotEngine(model, slots=3, slot_tokens=config.slot_tokens)
    new = RadixSlotEngine(model, slots=3, slot_tokens=config.slot_tokens)

    first = new.prefill_from([0, 1, 2], prompts, [0, 0, 0])

    assert torch.equal(first, old.prefill([0, 1, 2], prompts))


def test_a_suffix_prefill_over_copied_kv_matches_a_full_prefill(small):
    config, model, workloads = small
    prompt = workloads[0].requests[1].prompt
    engine = RadixSlotEngine(model, slots=3, slot_tokens=config.slot_tokens)
    full = engine.prefill_from([0], [prompt], [0])
    cut = len(prompt) - 2

    engine.load(1, 0, engine.export(0, 0, cut))
    reused = engine.prefill_from([1], [prompt], [cut])

    assert torch.equal(reused, full)
    assert torch.allclose(
        engine.cache[:, :, 1, :, : len(prompt)],
        engine.cache[:, :, 0, :, : len(prompt)],
        atol=1e-6,
    )


def test_the_slots_are_views_of_one_tensor(small):
    config, model, _ = small
    engine = RadixSlotEngine(model, slots=2, slot_tokens=config.slot_tokens)
    spec = config.model

    assert engine.kv_bytes == engine.cache.numel() * 4
    assert engine.kv_bytes_per_token == 2 * spec.layer_count * spec.embedding_dim * 4
    for layer in range(spec.layer_count):
        assert engine.keys[layer].untyped_storage().data_ptr() == (
            engine.cache.untyped_storage().data_ptr()
        )
        engine.keys[layer][1, 0, 3, 0] = 7.0
        assert engine.cache[layer, 0, 1, 0, 3, 0] == 7.0


def test_payload_cuts_copy_and_count_their_own_bytes():
    payload = torch.arange(2 * 2 * 3 * 5 * 4, dtype=torch.float32).view(2, 2, 3, 5, 4)
    payloads = TensorPayloads()

    upper, lower = payloads.split(payload, 2)
    head = payloads.head(payload, 3)

    assert torch.equal(torch.cat([upper, lower], dim=3), payload)
    assert torch.equal(head, payload[:, :, :, :3])
    for part, tokens in ((upper, 2), (lower, 3), (head, 3)):
        assert part.untyped_storage().data_ptr() != payload.untyped_storage().data_ptr()
        assert payloads.nbytes(part) == 2 * 2 * 3 * tokens * 4 * 4


def test_the_memory_pass_reads_the_tree_bytes_of_each_tick(small):
    config, model, workloads = small
    engine = RadixSlotEngine(model, slots=2, slot_tokens=config.slot_tokens)
    workload = workloads[2]

    run = run_pass(
        engine, workload, "reuse-lpm", config.cache.capacity_tokens, memory=True
    )

    assert run.tree_bytes == tuple(
        tokens * engine.kv_bytes_per_token for tokens in run.tick_cached_tokens
    )
    assert run.device_bytes == ()
    plain = run_pass(engine, workload, "reuse-lpm", config.cache.capacity_tokens)
    assert plain.tree_bytes == () and plain.outputs == run.outputs


def test_the_engine_refuses_a_prefill_without_a_suffix(small):
    config, model, workloads = small
    engine = RadixSlotEngine(model, slots=2, slot_tokens=config.slot_tokens)
    prompt = workloads[0].requests[0].prompt

    with pytest.raises(RadixServeError, match="suffix"):
        engine.prefill_from([0], [prompt], [len(prompt)])
    with pytest.raises(RadixServeError, match="distinct slot"):
        engine.prefill_from([0, 0], [prompt, prompt], [0, 0])
    with pytest.raises(RadixServeError, match="fit its slot"):
        engine.load(0, config.slot_tokens - 1, engine.export(1, 0, 2))
    with pytest.raises(RadixServeError, match="inside its slot"):
        engine.export(0, 3, 3)


@requires_mps
@pytest.mark.parametrize("mode", MODES)
def test_the_mps_engine_returns_the_cpu_reference_tokens(small, mode):
    config, model, workloads = small
    engine = RadixSlotEngine(
        model_on(model, "mps"), slots=2, slot_tokens=config.slot_tokens
    )
    assert engine.device.type == "mps"

    for workload in workloads:
        run = run_pass(
            engine, workload, mode, config.cache.capacity_tokens, memory=True
        )
        check_pass(run, workload, mode, 2, config.cache.capacity_tokens)
        assert len(run.device_bytes) == len(run.tick_ns) + 1
        assert all(type(value) is int and value > 0 for value in run.device_bytes)


def test_a_pass_frees_its_tree_without_the_cyclic_collector(small):
    config, model, workloads = small
    engine = RadixSlotEngine(model, slots=2, slot_tokens=config.slot_tokens)
    gc.collect()
    gc.disable()
    try:
        run = run_pass(engine, workloads[0], "reuse-fcfs", config.cache.capacity_tokens)
        alive = [item for item in gc.get_objects() if type(item) is RadixTree]
        edges = [item for item in gc.get_objects() if type(item).__name__ == "_Node"]
    finally:
        gc.enable()

    assert run.outputs == workloads[0].outputs
    assert alive == [] and edges == []
