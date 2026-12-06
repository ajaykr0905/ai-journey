"""The closed loop admits, hits and frees slots as the Day 89 rules say."""

import pytest

from ai_journey.radix_serve_config import MODES, RadixServeError
from ai_journey.radix_serve_schedule import ClosedLoop, new_tree, plan_pass
from ai_journey.radix_serve_tree import LengthPayloads, RadixTree
from ai_journey.radix_serve_workload import (
    BuiltWorkload,
    ServedRequest,
    build_workloads,
)
from ai_journey.serve_load_mix import closed_loop_schedule
from test_radix_serve_config import small_config
from test_radix_serve_workload import answer


def workloads():
    return {item.name: item for item in build_workloads(small_config(), answer)}


def handmade(prompts, outputs=2, after=None):
    after = after or [None] * len(prompts)
    requests = tuple(
        ServedRequest(index, f"r{index}", tuple(prompt), outputs, after[index])
        for index, prompt in enumerate(prompts)
    )
    answers = tuple((60 + index,) * outputs for index in range(len(prompts)))
    return BuiltWorkload("handmade", requests, answers)


@pytest.mark.parametrize("name", ["shared-system-prompt", "few-shot", "control"])
@pytest.mark.parametrize("batch", [1, 2, 3])
def test_without_waits_the_arrival_order_is_the_day_87_closed_loop(name, batch):
    workload = workloads()[name]
    day87 = closed_loop_schedule(workload.load_requests(), batch, 19)

    for mode in ("no-reuse", "reuse-fcfs"):
        plan = plan_pass(workload, batch, mode, 24)
        assert plan.schedule == day87


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("batch", [1, 2])
def test_every_prompt_token_is_either_a_hit_or_computed(mode, batch):
    for workload in workloads().values():
        plan = plan_pass(workload, batch, mode, 24)
        counts = plan.to_mapping()

        assert counts["prompt_tokens"] == workload.prompt_tokens
        assert (
            counts["hit_tokens"] + counts["computed_prefill_tokens"]
            == workload.prompt_tokens
        )
        for request, hit in zip(workload.requests, plan.hit_tokens):
            assert 0 <= hit <= len(request.prompt) - 1
        if mode == "no-reuse":
            assert counts["hit_tokens"] == counts["peak_cached_tokens"] == 0
        else:
            assert 0 < counts["peak_cached_tokens"] <= 24


def test_the_control_never_hits_and_the_shared_prompt_does():
    built = workloads()
    for mode in MODES[1:]:
        assert sum(plan_pass(built["control"], 1, mode, 24).hit_tokens) == 0
        shared = plan_pass(built["shared-system-prompt"], 1, mode, 24)
        assert shared.hit_tokens[0] == 0
        assert all(hit >= 12 for hit in shared.hit_tokens[1:])


def test_a_chat_turn_waits_for_its_previous_turn_and_reuses_its_answer():
    workload = workloads()["multi-turn-chat"]
    plan = plan_pass(workload, 2, "reuse-fcfs", 64)
    schedule = plan.schedule

    for request in workload.requests:
        if request.after is not None:
            earlier = workload.requests[request.after]
            assert (
                schedule.admitted_tick[request.index]
                > schedule.completed_tick[earlier.index]
            )
            history = len(earlier.prompt) + earlier.output_tokens - 1
            assert plan.hit_tokens[request.index] == history


def test_longest_prefix_first_admits_the_cached_template_first():
    shared, other = (5, 6, 7, 8), (9, 9, 9, 9)
    workload = handmade([shared + (1,), other + (2,), shared + (3,)])

    fcfs = plan_pass(workload, 1, "reuse-fcfs", 64)
    lpm = plan_pass(workload, 1, "reuse-lpm", 64)

    assert [tick.admitted for tick in fcfs.schedule.ticks if tick.admitted] == [
        (0,),
        (1,),
        (2,),
    ]
    assert [tick.admitted for tick in lpm.schedule.ticks if tick.admitted] == [
        (0,),
        (2,),
        (1,),
    ]
    assert lpm.hit_tokens == (0, 0, 4) == fcfs.hit_tokens


def test_a_tie_keeps_the_queue_order():
    workload = handmade([(1, 2, 3), (4, 5, 6), (7, 8, 9)])

    plan = plan_pass(workload, 1, "reuse-lpm", 64)

    assert [tick.admitted for tick in plan.schedule.ticks if tick.admitted] == [
        (0,),
        (1,),
        (2,),
    ]


def test_a_full_prompt_hit_still_computes_its_last_token():
    workload = handmade([(1, 2, 3), (1, 2, 3)])

    plan = plan_pass(workload, 1, "reuse-fcfs", 64)

    assert plan.hit_tokens == (0, 2)
    assert plan.tick_prefill_tokens[plan.schedule.admitted_tick[1]] == 1


def test_a_small_tree_evicts_and_the_counts_add_up():
    workload = workloads()["few-shot"]
    plan = plan_pass(workload, 1, "reuse-fcfs", 19)
    counts = plan.to_mapping()

    assert counts["evicted_tokens"] > 0
    assert counts["peak_cached_tokens"] == 19
    assert (
        counts["inserted_tokens"] - counts["evicted_tokens"]
        == counts["final_cached_tokens"]
    )


def test_the_loop_refuses_a_mode_without_its_tree_and_a_bad_batch():
    requests = workloads()["control"].requests

    with pytest.raises(RadixServeError, match="need a tree"):
        ClosedLoop(requests, 1, "reuse-fcfs", None)
    with pytest.raises(RadixServeError, match="need a tree"):
        ClosedLoop(requests, 1, "no-reuse", RadixTree(8, LengthPayloads()))
    with pytest.raises(RadixServeError, match="batch_size"):
        ClosedLoop(requests, 0, "no-reuse", None)
    with pytest.raises(RadixServeError, match="mode"):
        new_tree("reuse", 8, LengthPayloads())
    with pytest.raises(RadixServeError, match="index order"):
        ClosedLoop(requests[1:], 1, "no-reuse", None)


def test_a_finished_loop_has_no_more_work():
    workload = handmade([(1, 2)])
    loop = ClosedLoop(workload.requests, 1, "no-reuse", None)
    while not loop.done:
        loop.begin()
        loop.end(workload.outputs, lambda slot, start, stop: None)

    with pytest.raises(RadixServeError, match="no more work"):
        loop.begin()
    assert loop.schedule().total_tokens == 2
