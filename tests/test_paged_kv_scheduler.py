"""Tests of the FCFS scheduler that preempts the latest group when blocks run out."""

import random

import pytest

from ai_journey import paged_kv_scheduler
from ai_journey.paged_kv_blocks import (
    CPU,
    WAITING,
    PagedKVError,
    PoolConfig,
    SwapSpaceError,
)
from ai_journey.paged_kv_scheduler import (
    RECOMPUTE,
    SWAP,
    FcfsScheduler,
    Request,
    SchedulerError,
)

SMALL = (
    Request("A", (1, 2, 3), ((11, 12, 13, 14, 15),)),
    Request("B", (4, 5, 6), ((21, 22), (31, 32, 33))),
    Request("C", (7,), ((41, 42, 43),), arrival=1),
)


def trace(mode, requests=SMALL, pool=None):
    scheduler = FcfsScheduler(pool or PoolConfig(2, 8, cpu_blocks=8), requests, mode)
    steps = []
    while not scheduler.done:
        steps.append(scheduler.step())
        scheduler.manager.check()
    return scheduler, steps


def test_the_small_run_preempts_the_latest_group_by_swap():
    scheduler, steps = trace(SWAP)

    assert steps[0] == [
        {"event": "admit", "group": "A", "blocks": [0, 1]},
        {"event": "admit", "group": "B", "blocks": [2, 3]},
    ]
    # C arrives at step 1; B's two samples copy the shared last prompt block.
    assert steps[1][1] == {
        "event": "decode",
        "group": "B",
        "tokens": 2,
        "new_blocks": 1,
        "copies": 1,
    }
    assert steps[1][2] == {"event": "admit", "group": "C", "blocks": [5]}
    # At step 2, B needs 2 blocks and 1 is free: C, the latest, leaves whole.
    assert steps[2][1] == {
        "event": "preempt",
        "group": "C",
        "mode": SWAP,
        "pairs": [[5, 0]],
    }
    assert steps[2][3] == {"event": "finish", "sequence": "B.0", "freed": [4, 7]}
    # No swap-in in a step with a preemption; C returns at step 3.
    assert [event["event"] for event in steps[2]].count("swap_in") == 0
    assert steps[3][-1] == {"event": "swap_in", "group": "C", "pairs": [[0, 4]]}
    summary = scheduler.summary()
    assert (summary.steps, summary.verified_sequences, summary.appended_tokens) == (
        7,
        4,
        13,
    )
    assert (summary.peak_gpu_blocks, summary.peak_cpu_blocks) == (8, 1)
    assert (summary.allocations, summary.copies) == (6, 1)
    assert (summary.filled_slot_steps, summary.allocated_slot_steps) == (46, 54)


def test_the_small_run_recomputes_a_group_of_one_sequence():
    scheduler, steps = trace(RECOMPUTE)

    assert steps[2][1] == {
        "event": "preempt",
        "group": "C",
        "mode": RECOMPUTE,
        "blocks": [5],
    }
    assert steps[3][-1] == {"event": "restore", "group": "C", "blocks": [4]}
    summary = scheduler.summary()
    assert (summary.recomputes, summary.recomputed_tokens, summary.swap_outs) == (
        1,
        1,
        0,
    )
    assert summary.peak_cpu_blocks == 0


# A grows to 7 of the 8 blocks; B's two samples hold 4 distinct blocks at
# step 4, when B, the latest group, needs 2 blocks and 1 is free.
GROWING = (
    Request("A", (1, 2), (tuple(range(100, 112)),)),
    Request("B", (9,), (tuple(range(200, 205)), tuple(range(300, 305)))),
)


def test_recompute_mode_swaps_a_group_of_several_sequences():
    scheduler, steps = trace(RECOMPUTE, GROWING, PoolConfig(2, 8, cpu_blocks=4))
    preemptions = [
        (number, event)
        for number, step in enumerate(steps)
        for event in step
        if event["event"] == "preempt"
    ]

    assert [
        (number, event["group"], event["mode"]) for number, event in preemptions
    ] == [(4, "B", SWAP)]
    assert len(preemptions[0][1]["pairs"]) == 4
    assert scheduler.summary().verified_sequences == 3
    assert scheduler.summary().peak_cpu_blocks == 4


def test_a_full_cpu_pool_stops_a_swap_run():
    with pytest.raises(SwapSpaceError):
        trace(SWAP, GROWING, PoolConfig(2, 8, cpu_blocks=3))


def test_an_earlier_group_can_take_the_reserve_before_a_new_group_decodes():
    # B enters at step 0 with its prompt block and one reserve block. At step
    # 1, A decodes first and takes that block, so B leaves at its first
    # decode step. The reserve is a test at entry, not a held block.
    requests = (Request("A", (1, 2), ((3, 4),)), Request("B", (5, 6), ((7,),)))
    scheduler = FcfsScheduler(PoolConfig(2, 3, cpu_blocks=3), requests, SWAP)

    assert [event["event"] for event in scheduler.step()] == ["admit", "admit"]
    assert scheduler.step() == [
        {"event": "decode", "group": "A", "tokens": 1, "new_blocks": 1, "copies": 0},
        {"event": "preempt", "group": "B", "mode": SWAP, "pairs": [[1, 0]]},
    ]
    assert "cannot preempt" not in paged_kv_scheduler.__doc__
    assert "preempted at its first decode step" in " ".join(
        paged_kv_scheduler.__doc__.split()
    )


def test_a_cpu_pool_as_large_as_the_gpu_pool_can_run_out():
    # C leaves for the CPU at step 1 with 7 blocks. A and B then fill the
    # 10 GPU blocks, and at step 5 B needs 5 CPU blocks while 3 are free.
    requests = (
        Request("A", (1,), (tuple(range(10, 18)),)),
        Request("B", (2,), (tuple(range(20, 28)),)),
        Request("C", tuple(range(30, 37)), ((40,),)),
    )
    scheduler = FcfsScheduler(PoolConfig(1, 10, cpu_blocks=10), requests, SWAP)

    with pytest.raises(SwapSpaceError, match="5 cpu blocks are needed .* holds 3"):
        scheduler.run()
    assert scheduler.step_count == 5
    assert "SwapSpaceError" in paged_kv_scheduler.__doc__


def test_idle_steps_wait_for_a_late_arrival():
    requests = (Request("late", (1,), ((2,),), arrival=3),)
    scheduler, steps = trace(SWAP, requests, PoolConfig(2, 4))

    assert steps[:3] == [[], [], []]
    assert steps[3] == [{"event": "admit", "group": "late", "blocks": [0]}]
    assert scheduler.summary().steps == 5


@pytest.mark.parametrize(
    "arguments",
    [
        ("bad name", (1,), ((2,),)),
        ("A", (), ((2,),)),
        ("A", (1,), ()),
        ("A", (1,), ((),)),
        ("A", (1,), [(2,)]),
        ("A", (1,), ((2,),), -1),
        ("A", (1,), ((True,),)),
    ],
)
def test_requests_refuse_bad_fields(arguments):
    with pytest.raises(PagedKVError):
        Request(*arguments)


@pytest.mark.parametrize(("length", "samples"), [(31, 1), (30, 11)])
def test_a_request_name_must_leave_space_for_its_sequence_names(length, samples):
    # Sample i is <name>.<i>, and a sequence name has at most 32 characters.
    # Before this check, admit refused the name after the scheduler removed
    # the request from its queue. The scheduler then reported done, with no
    # sequence verified.
    name = "a" * length
    outputs = tuple((2,) for _ in range(samples))
    with pytest.raises(PagedKVError, match=f"sequence name {name}.{samples - 1} "):
        Request(name, (1,), outputs)

    shorter = Request(name[1:], (1,), outputs)
    summary = FcfsScheduler(PoolConfig(2, 32), (shorter,), SWAP).run()
    assert len(shorter.sequences[-1]) == 32
    assert summary.verified_sequences == summary.sequences == samples


def test_the_scheduler_refuses_bad_runs():
    pool = PoolConfig(2, 8)
    one = Request("A", (1,), ((2,),))
    for requests, message in (
        ((), "tuple of 1"),
        ((one, one), "repeat"),
        ((Request("A", (1,), ((2,),), 2), Request("B", (1,), ((2,),))), "arrival"),
        ((Request("A", (1,) * 15, ((2,) * 2,)),), "cannot fit alone"),
    ):
        with pytest.raises(PagedKVError, match=message):
            FcfsScheduler(pool, requests, SWAP)
    with pytest.raises(PagedKVError, match="mode"):
        FcfsScheduler(pool, (one,), "drop")
    with pytest.raises(TypeError):
        FcfsScheduler((2, 8), (one,), SWAP)
    scheduler = FcfsScheduler(pool, (Request("A", (1,), ((2, 3, 4),)),), SWAP)
    with pytest.raises(SchedulerError, match="did not finish"):
        scheduler.run(max_steps=2)
    finished = FcfsScheduler(pool, (one,), SWAP)
    finished.run()
    with pytest.raises(SchedulerError, match="finished"):
        finished.step()


def workload(seed, count, block_size):
    """Draw requests with 1 to 3 samples, ragged lengths and bursty arrivals."""

    rng = random.Random(seed)
    token = 0
    arrival = 0
    requests = []
    for index in range(count):
        arrival += rng.choice((0, 0, 1, 2))
        length = rng.randint(1, 3 * block_size)
        prompt = tuple(range(token, token + length))
        token += length
        outputs = []
        for _ in range(rng.choice((1, 1, 2, 3))):
            length = rng.randint(1, 5 * block_size)
            outputs.append(tuple(range(token, token + length)))
            token += length
        requests.append(Request(f"r{index}", prompt, tuple(outputs), arrival))
    return tuple(requests)


def check_step_rules(scheduler, events, rank):
    """Check the FCFS and preemption rules on the events of one step."""

    kinds = [event["event"] for event in events]
    decoded = [rank[event["group"]] for event in events if event["event"] == "decode"]
    preempted = [
        rank[event["group"]] for event in events if event["event"] == "preempt"
    ]
    # Groups decode earliest first; the latest group goes first, all of it.
    assert decoded == sorted(decoded)
    assert preempted == sorted(preempted, reverse=True)
    if decoded and preempted:
        assert max(decoded) < min(preempted)
    for event in events:
        if event["event"] == "preempt":
            group = event["group"]
            if group in scheduler.manager.groups():
                location = scheduler.manager.location(group)
                assert location in (CPU, WAITING)
                tables = [
                    scheduler.manager.table(name)
                    for name in scheduler.manager.sequences(group)
                ]
                assert {table.location for table in tables} == {location}
    # A step with a preemption neither swaps in nor admits.
    if preempted:
        assert not {"swap_in", "admit", "restore"} & set(kinds)
    if "admit" in kinds or "restore" in kinds:
        assert not scheduler.queues()["swapped"]
    admitted = [
        rank[event["group"]]
        for event in events
        if event["event"] in ("admit", "restore")
    ]
    assert admitted == sorted(admitted)


@pytest.mark.parametrize("mode", [SWAP, RECOMPUTE])
@pytest.mark.parametrize("seed", range(12))
def test_random_workloads_finish_with_every_sequence_read_back(mode, seed):
    block_size = (1, 2, 4, 8)[seed % 4]
    requests = workload(seed, 40, block_size)
    worst = max(
        request.worst_blocks(block_size) + len(request.outputs) for request in requests
    )
    pool = PoolConfig(block_size, worst + seed % 5, cpu_blocks=4096)
    scheduler = FcfsScheduler(pool, requests, mode)
    rank = {request.name: index for index, request in enumerate(requests)}
    while not scheduler.done:
        events = scheduler.step()
        scheduler.manager.check()
        check_step_rules(scheduler, events, rank)
        queues = scheduler.queues()
        for queue in queues.values():
            assert [rank[name] for name in queue] == sorted(
                rank[name] for name in queue
            )

    summary = scheduler.summary()
    assert summary.verified_sequences == summary.sequences
    assert summary.admissions == len(requests)
    assert summary.appended_tokens == sum(
        len(output) for request in requests for output in request.outputs
    )
    assert summary.swap_outs == summary.swap_ins
    assert summary.swapped_out_blocks == summary.swapped_in_blocks
    assert summary.peak_gpu_blocks <= pool.gpu_blocks
    assert summary.filled_slot_steps <= summary.allocated_slot_steps
    assert scheduler.manager.used_gpu_blocks == scheduler.manager.used_cpu_blocks == 0
    if mode == SWAP:
        assert summary.recomputes == 0


def test_the_random_workloads_reach_preemption_in_both_modes():
    totals = {SWAP: 0, RECOMPUTE: 0}
    for seed in range(12):
        block_size = (1, 2, 4, 8)[seed % 4]
        requests = workload(seed, 40, block_size)
        worst = max(
            request.worst_blocks(block_size) + len(request.outputs)
            for request in requests
        )
        for mode in totals:
            pool = PoolConfig(block_size, worst + seed % 5, cpu_blocks=4096)
            summary = FcfsScheduler(pool, requests, mode).run()
            totals[mode] += summary.swap_outs + summary.recomputes
    assert totals[SWAP] > 50 and totals[RECOMPUTE] > 50
