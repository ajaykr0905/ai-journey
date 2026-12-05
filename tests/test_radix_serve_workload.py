"""The Day 89 workloads draw the Day 87 prompts, and a chat resends its history."""

from hashlib import sha256

import pytest

from ai_journey.prefix_cache_workload import FewShot, MultiTurnChat, SharedSystemPrompt
from ai_journey.radix_serve_config import WORKLOAD_NAMES, RadixServeError
from ai_journey.radix_serve_workload import (
    build_workload,
    build_workloads,
    outputs_sha256,
    replay,
    workload_sha256,
)
from test_radix_serve_config import small_config


def answer(request):
    """A stand-in model: a seeded answer of the declared length."""

    digest = sha256(request.request_id.encode("ascii")).digest()
    return tuple(digest[k] % 64 for k in range(request.output_tokens))


def specs(config):
    return {item.name: item for item in config.workloads.workloads}


def test_the_workloads_follow_the_fixed_order_with_one_output_each():
    config = small_config()
    built = build_workloads(config, answer)

    assert [item.name for item in built] == list(WORKLOAD_NAMES)
    for workload in built:
        assert len(workload.requests) == len(workload.outputs) == 4
        assert [request.index for request in workload.requests] == [0, 1, 2, 3]
        for request, output in zip(workload.requests, workload.outputs):
            assert output == answer(request)
            assert max(len(request.prompt) + len(output), 0) <= config.slot_tokens


@pytest.mark.parametrize("name", ["shared-system-prompt", "few-shot"])
def test_fixed_prompts_are_the_day_87_prompts_and_output_lengths(name):
    config = small_config()
    spec = specs(config)[name]
    assert isinstance(spec, (SharedSystemPrompt, FewShot))
    day87 = spec.build(config.workloads.seed, config.model.vocab_size)

    built = build_workload(spec, config.workloads.seed, 64, answer)

    assert [r.prompt for r in built.requests] == [r.prompt for r in day87]
    assert [r.request_id for r in built.requests] == [r.request_id for r in day87]
    assert [r.output_tokens for r in built.requests] == [len(r.output) for r in day87]
    assert {r.after for r in built.requests} == {None}


def test_a_chat_that_replays_the_day_87_answers_has_the_day_87_prompts():
    config = small_config()
    spec = specs(config)["multi-turn-chat"]
    assert isinstance(spec, MultiTurnChat)
    day87 = spec.build(config.workloads.seed, config.model.vocab_size)

    built = build_workload(
        spec,
        config.workloads.seed,
        64,
        replay(tuple(item.output for item in day87)),
    )

    assert [r.prompt for r in built.requests] == [r.prompt for r in day87]
    assert [r.request_id for r in built.requests] == [r.request_id for r in day87]
    ids = [r.request_id for r in built.requests]
    assert [None if r.after is None else ids[r.after] for r in built.requests] == [
        r.after for r in day87
    ]


def test_each_chat_turn_resends_the_answers_that_the_model_returned():
    config = small_config()
    built = build_workload(
        specs(config)["multi-turn-chat"], config.workloads.seed, 64, answer
    )
    requests = built.requests

    assert [r.request_id for r in requests] == [
        "chat-00-turn-00",
        "chat-01-turn-00",
        "chat-00-turn-01",
        "chat-01-turn-01",
    ]
    for later, earlier in ((2, 0), (3, 1)):
        history = requests[earlier].prompt + built.outputs[earlier]
        assert requests[later].after == earlier
        assert requests[later].prompt[: len(history)] == history
        assert len(requests[later].prompt) > len(history)


def test_control_prompts_start_with_their_own_index():
    config = small_config()
    spec = specs(config)["control"]
    built = build_workload(spec, config.workloads.seed, 64, answer)

    assert [r.prompt[0] for r in built.requests] == [0, 1, 2, 3]
    for request in built.requests:
        assert 4 <= len(request.prompt) <= 10
        assert 2 <= request.output_tokens <= 3
    again = build_workload(spec, config.workloads.seed, 64, answer)
    assert again == built


@pytest.mark.parametrize(
    "respond",
    [
        lambda request: (1,) * (request.output_tokens + 1),
        lambda request: (64,) * request.output_tokens,
        lambda request: (-1,) * request.output_tokens,
    ],
)
def test_an_answer_of_the_wrong_length_or_vocabulary_is_refused(respond):
    config = small_config()

    with pytest.raises(RadixServeError, match="declared count"):
        build_workloads(config, respond)


def test_the_digests_change_with_a_prompt_or_an_output():
    config = small_config()
    first = build_workloads(config, answer)
    other = build_workloads(config, lambda request: tuple(reversed(answer(request))))

    assert workload_sha256(first[0]) == workload_sha256(other[0])
    assert workload_sha256(first[1]) != workload_sha256(other[1])
    assert outputs_sha256(first[0].outputs) != outputs_sha256(other[0].outputs)


def test_replay_refuses_a_request_without_an_output():
    config = small_config()

    with pytest.raises(RadixServeError, match="more requests"):
        build_workload(specs(config)["control"], 89, 64, replay(()))
