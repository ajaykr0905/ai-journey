"""Greedy speculative decoding returns the tokens of plain greedy decoding.

The decode tests compare the engine with ``transformer_cache.generate_cached``,
one request at a time, token for token. So they need the argmax of an
extend pass to equal the argmax of one-token steps. Float rounding differs
between BLAS builds and devices, so one test measures that rounding on the
host that runs it. It fails when the rounding comes near the smallest lead
of a reference token. The MPS tests run only where torch reports an Apple
GPU through MPS, and they need the shared timing lock.
"""

import itertools
from pathlib import Path

import pytest
import torch

from ai_journey.serve_load_engine import (
    build_model,
    model_on,
    reference_margin,
    reference_outputs,
)
from ai_journey.spec_decode_config import SpecDecodeError, load_config, parameter_count
from ai_journey.spec_decode_engine import (
    ModelDrafter,
    NgramDrafter,
    VerifyEngine,
    serve_mix,
    serve_request,
)
from ai_journey.spec_decode_mix import build_mix
from test_spec_decode_config import small_config

ROOT = Path(__file__).resolve().parents[1]
PINNED = load_config(ROOT / "config/day-88-spec-decode.json")
requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="needs an Apple GPU that torch reports through MPS",
)


def reference(model, requests):
    return reference_outputs(model, tuple(item.load_request() for item in requests))


@pytest.fixture(scope="module")
def small():
    config = small_config()
    target = build_model(config.target)
    draft = build_model(config.draft)
    requests = build_mix(config)
    return config, target, draft, requests, reference(target, requests)


def drafters(config, draft_engine):
    yield "draft-model", ModelDrafter(draft_engine)
    yield "ngram", NgramDrafter(config.ngram, config.slot_tokens)


@pytest.mark.parametrize("draft_tokens", [1, 2, 4, 8])
def test_every_drafter_returns_the_plain_greedy_tokens(small, draft_tokens):
    config, target, draft, requests, expected = small
    engine = VerifyEngine(target, slot_tokens=config.slot_tokens)
    draft_engine = VerifyEngine(draft, slot_tokens=config.slot_tokens)

    plain = serve_mix(engine, None, requests, 0)
    assert tuple(run.tokens for run in plain) == expected
    for name, drafter in drafters(config, draft_engine):
        runs = serve_mix(engine, drafter, requests, draft_tokens)
        assert tuple(run.tokens for run in runs) == expected, name


def test_each_step_drafts_at_most_k_and_the_trace_returns_every_token(small):
    config, target, draft, requests, _ = small
    engine = VerifyEngine(target, slot_tokens=config.slot_tokens)
    draft_engine = VerifyEngine(draft, slot_tokens=config.slot_tokens)

    for _, drafter in drafters(config, draft_engine):
        for request, run in zip(requests, serve_mix(engine, drafter, requests, 4)):
            emitted = 1
            for drafted, accepted in zip(run.drafted, run.accepted, strict=True):
                assert 0 <= accepted <= drafted
                assert drafted <= min(4, request.output_tokens - emitted - 1)
                emitted += accepted + 1
            assert emitted == request.output_tokens == len(run.tokens)
    for request, run in zip(requests, serve_mix(engine, None, requests, 0)):
        assert run.drafted == run.accepted == (0,) * (request.output_tokens - 1)
        assert run.draft_ns == 0


def test_the_target_as_its_own_draft_accepts_every_draft_and_the_bonus(small):
    config, target, _, requests, expected = small
    engine = VerifyEngine(target, slot_tokens=config.slot_tokens)
    drafter = ModelDrafter(VerifyEngine(target, slot_tokens=config.slot_tokens))

    runs = serve_mix(engine, drafter, requests, 3)

    assert tuple(run.tokens for run in runs) == expected
    for run in runs:
        assert run.accepted == run.drafted
        assert len(run.drafted) < len(run.tokens) - 1


class PoisonedDrafter:
    """Fill every stale KV row of both slots with large finite values."""

    def __init__(self, inner, engines):
        self.inner, self.engines = inner, engines

    def begin(self, prompt):
        self.inner.begin(prompt)

    def propose(self, context, width):
        return self.inner.propose(context, width)

    def settle(self, valid):
        self.inner.settle(valid)
        for engine, rows in zip(self.engines, (valid, getattr(self.inner, "valid", 0))):
            for tensor in (*engine.keys, *engine.values):
                tensor[:, :, rows:] = 1.0e4


def test_a_rollback_hides_every_stale_row_from_later_queries(small):
    config, target, draft, requests, expected = small
    engine = VerifyEngine(target, slot_tokens=config.slot_tokens)
    draft_engine = VerifyEngine(draft, slot_tokens=config.slot_tokens)

    for name, drafter in drafters(config, draft_engine):
        engines = (engine, draft_engine) if name == "draft-model" else (engine,)
        poisoned = PoisonedDrafter(drafter, engines)
        runs = serve_mix(engine, poisoned, requests, 4)
        assert tuple(run.tokens for run in runs) == expected, name
        assert any(sum(run.drafted) > sum(run.accepted) for run in runs)


def test_one_extend_pass_equals_one_token_steps(small):
    config, target, _, requests, _ = small
    prompt = list(requests[0].prompt)
    tokens = [3, 1, 4, 1, 5]
    one = VerifyEngine(target, slot_tokens=config.slot_tokens)
    many = VerifyEngine(target, slot_tokens=config.slot_tokens)
    one.prefill([0], [prompt])
    many.prefill([0], [prompt])

    stepped = [
        int(one.extend(one.tokens([token]), len(prompt) + offset)[0])
        for offset, token in enumerate(tokens)
    ]
    batched = many.extend(many.tokens(tokens), len(prompt)).tolist()

    assert batched == stepped
    end = len(prompt) + len(tokens)
    for left, right in zip(one.keys + one.values, many.keys + many.values):
        torch.testing.assert_close(left[:, :, :end], right[:, :, :end])


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=requires_mps)])
def test_float_rounding_stays_far_below_the_smallest_reference_lead(small, device):
    """No token check of the small models rests on a near-tie of two logits.

    An extend pass, a one-token step and a full forward pass sum in other
    orders, so their logits differ by float rounding. This test measures the
    largest difference between one extend pass over each reference output
    and a full forward pass on the CPU. The full pass gives each reference
    token a lead over every other logit. An extend pass can return another
    token only when twice that difference reaches the lead. The test
    requires the smallest lead to be more than ten times the difference.
    """

    config, target, _, requests, expected = small
    lead = reference_margin(
        target, tuple(item.load_request() for item in requests), expected
    )
    model = model_on(target, device)
    engine = VerifyEngine(model, slot_tokens=config.slot_tokens)
    logits = []
    rounding = 0.0
    for request, output in zip(requests, expected, strict=True):
        prompt = list(request.prompt)
        engine.prefill([0], [prompt])
        hook = model.lm_head.register_forward_hook(
            lambda module, inputs, result: logits.append(result.cpu())
        )
        try:
            engine.extend(engine.tokens(output[:-1]), len(prompt))
        finally:
            hook.remove()
        with torch.inference_mode():
            full, _ = target(torch.tensor([[*prompt, *output[:-1]]]))
        gap = (logits.pop() - full[0, len(prompt) :]).abs().max()
        rounding = max(rounding, float(gap))

    assert not logits
    assert 10 * rounding < lead, (rounding, lead)


def test_the_clock_splits_each_request_into_ttft_draft_and_verify(small):
    config, target, draft, requests, _ = small
    engine = VerifyEngine(target, slot_tokens=config.slot_tokens)
    request = requests[0]

    counter = itertools.count(start=10, step=1)
    plain = serve_request(engine, None, request, 0, clock=lambda: next(counter))
    assert plain.ttft_ns == 1
    assert plain.verify_ns == request.output_tokens - 1
    counter = itertools.count(start=10, step=1)
    drafter = ModelDrafter(VerifyEngine(draft, slot_tokens=config.slot_tokens))
    run = serve_request(engine, drafter, request, 2, clock=lambda: next(counter))
    assert run.ttft_ns == 1
    assert run.draft_ns == run.verify_ns == len(run.drafted)


def test_a_step_needs_a_matching_drafter_and_room_in_the_slot(small):
    config, target, draft, requests, _ = small
    engine = VerifyEngine(target, slot_tokens=config.slot_tokens)

    with pytest.raises(SpecDecodeError, match="plain decoding"):
        serve_request(engine, None, requests[0], 2)
    with pytest.raises(SpecDecodeError, match="k >= 1"):
        serve_request(engine, ModelDrafter(engine), requests[0], 0)
    with pytest.raises(SpecDecodeError, match="in the slot"):
        engine.extend(engine.tokens([1, 2]), config.slot_tokens - 1)
    with pytest.raises(TypeError):
        ModelDrafter(target)


def test_the_pinned_models_are_seeded_draws_of_the_declared_size():
    target, draft = build_model(PINNED.target), build_model(PINNED.draft)

    assert target.parameter_count == parameter_count(PINNED.target)
    assert (
        draft.parameter_count
        == parameter_count(PINNED.draft)
        < (target.parameter_count)
    )


def test_two_pinned_requests_decode_to_the_reference_with_k_8():
    target, draft = build_model(PINNED.target), build_model(PINNED.draft)
    requests = build_mix(PINNED)[:2]
    expected = reference(target, requests)
    engine = VerifyEngine(target, slot_tokens=PINNED.slot_tokens)

    for _, drafter in drafters(PINNED, VerifyEngine(draft, slot_tokens=112)):
        runs = serve_mix(engine, drafter, requests, 8)
        assert tuple(run.tokens for run in runs) == expected


@requires_mps
def test_on_mps_every_drafter_returns_the_cpu_reference(small):
    config, target, draft, requests, expected = small
    engine = VerifyEngine(model_on(target, "mps"), slot_tokens=config.slot_tokens)
    draft_engine = VerifyEngine(model_on(draft, "mps"), slot_tokens=config.slot_tokens)

    assert tuple(run.tokens for run in serve_mix(engine, None, requests, 0)) == (
        expected
    )
    for name, drafter in drafters(config, draft_engine):
        runs = serve_mix(engine, drafter, requests, 4)
        assert tuple(run.tokens for run in runs) == expected, name
