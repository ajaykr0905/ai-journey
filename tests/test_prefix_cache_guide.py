"""Tests that the Day 87 guide states what the simulator, the model and the config hold."""

import re
import shlex
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey import prefix_cache_cli
from ai_journey.inference_work import estimate_prefill_work
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.prefix_cache_config import load_config
from ai_journey.prefix_cache_disagg import load_inputs, model_cells
from ai_journey.prefix_cache_lifecycle import KVCacheManager, replay_design_example
from ai_journey.prefix_cache_report import cache_mapping
from ai_journey.prefix_cache_workload import run_workload

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/prefix-cache-disaggregation-lab.md"
CONFIG = load_config(ROOT / "config/day-87-prefix-cache.json")
COMMAND = ["python", "-m", "ai_journey.prefix_cache_cli"]
MODEL_HEADER = (
    "| Prompt | Output | Prefill ms | Decode step ms | Colocated step ms | "
    "Interference removed ms | NVLink KV move ms | NVLink | InfiniBand KV move ms | "
    "InfiniBand share | InfiniBand | Prefill GPUs |"
)


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def tables(header):
    lines = guide().splitlines()
    found = []
    for index, line in enumerate(lines):
        if line != header:
            continue
        rows = []
        for row in lines[index + 2 :]:
            if not row.startswith("|"):
                break
            rows.append([cell.strip() for cell in row.strip("|").split("|")])
        found.append(rows)
    return found


@pytest.fixture(scope="module")
def cache():
    return cache_mapping(CONFIG)


@pytest.fixture(scope="module")
def cells():
    inputs, _ = load_inputs(CONFIG, ROOT / "config")
    return model_cells(inputs)


def test_every_documented_command_parses_and_names_the_config():
    commands = []
    for block in re.findall(r"```bash\n(.*?)```", guide(), flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            for start in range(len(words)):
                if words[start : start + len(COMMAND)] == COMMAND:
                    commands.append(words[start + len(COMMAND) :])

    assert [words[0] for words in commands] == [
        "simulate",
        "workload",
        "disaggregate",
        "verify",
    ]
    for words in commands:
        prefix_cache_cli.build_parser().parse_args(words)
        if "--config" in words:
            assert (ROOT / words[words.index("--config") + 1]).is_file()
    assert f"`{prefix_cache_cli.PROG}`" in guide()


def ids(values):
    return ", ".join(str(value) for value in values) or "none"


def test_the_worked_example_is_the_simulator_output():
    _, trace = replay_design_example()
    expected = []
    for entry in trace:
        step, result = entry.step, entry.result
        if step.operation == "admit":
            what = f"admit {step.request_id}, {result.prompt_tokens} prompt tokens"
            row = [ids(result.hit_blocks), ids(result.new_blocks), ids(result.evicted)]
        elif step.operation == "decode":
            what = f"decode {step.request_id}, {len(result)} tokens"
            new = [one.block for one in result if one.allocated]
            row = ["none", ids(new), ids([b for one in result for b in one.evicted])]
        elif step.operation == "finish":
            what, row = f"finish {step.request_id}", ["none", "none", "none"]
        else:
            what, row = f"evict {step.count} blocks", ["none", "none", ids(result)]
        expected.append(
            [
                str(step.time),
                "yes" if step.from_page else "no",
                what,
                *row,
                ids(entry.table(step.request_id)),
                ids(entry.free_queue),
                ids(entry.cached_free),
            ]
        )
    header = (
        "| Time | From the page | Step | Hits | New blocks | Evicted | Block table | "
        "Free queue after the step | Cached free blocks |"
    )

    assert tables(header) == [expected]
    text = flat(guide())
    assert "20 of 58 prompt tokens hit, so the hit rate is 0.345" in text
    assert "`page facts_matching=5/5`" in text


def test_the_workload_and_hit_rate_tables_are_the_grid_runs(cache):
    workloads = [
        [
            item["name"],
            str(item["requests"]),
            str(item["prompt_tokens"]),
            str(item["output_tokens"]),
            str(item["longest_request_tokens"]),
        ]
        for item in cache["workloads"]
    ]
    runs = [
        [
            run["workload"],
            str(run["block_size"]),
            str(run["cache_tokens"]),
            decimal_text(
                Fraction(run["hit_rate"]["numerator"], run["hit_rate"]["denominator"]),
                3,
            ),
            str(run["hit_tokens"]),
            str(run["peak_used_blocks"]),
            str(run["peak_used_tokens"]),
            str(run["peak_logical_blocks"]),
            str(run["evictions"]),
            str(run["admission_waits"]),
        ]
        for run in cache["runs"]
    ]

    assert tables(
        "| Workload | Requests | Prompt tokens | Output tokens | Longest request |"
    ) == [workloads]
    assert tables(
        "| Workload | Block size | Cache tokens | Hit rate | Saved prefill tokens | "
        "Peak used blocks | Peak used tokens | Peak logical blocks | Evictions | "
        "Admission waits |"
    ) == [runs]


def test_the_findings_quote_the_runs(cache):
    by_key = {
        (run["workload"], run["block_size"], run["cache_tokens"]): run
        for run in cache["runs"]
    }
    text = flat(guide())
    system = CONFIG.grid.workloads[0].system_tokens

    assert f"{system // 16 * 16} of the {system} system tokens" in text
    assert f"only {system // 64 * 64} fill whole 64-token blocks" in text
    assert by_key[("multi-turn-chat", 16, 4096)]["hit_rate"]["decimal"].startswith(
        "0.260"
    )
    assert "the hit rate falls to 0.261. At 8192 tokens, it is 0.830" in text
    assert "At 4096 tokens, the hit rate is 0.689. At 8192 tokens, it is 0.797" in text
    shared = by_key[("shared-system-prompt", 16, 4096)]
    assert (
        f"{shared['peak_used_blocks']} used blocks hold "
        f"{shared['peak_logical_blocks']} logical blocks"
    ) in text


def test_each_block_size_finding_holds_for_its_pairs_of_runs(cache):
    small, large = CONFIG.grid.block_sizes
    by_key = {
        (run["workload"], run["block_size"], run["cache_tokens"]): run
        for run in cache["runs"]
    }
    pairs = [
        (by_key[(item.name, small, tokens)], by_key[(item.name, large, tokens)])
        for item in CONFIG.grid.workloads
        for tokens in CONFIG.grid.cache_tokens
    ]
    text = flat(guide())

    assert all(wide["hit_tokens"] < narrow["hit_tokens"] for narrow, wide in pairs)
    lower = [
        (narrow, wide)
        for narrow, wide in pairs
        if wide["peak_used_tokens"] <= narrow["peak_used_tokens"]
    ]
    assert f"The grid has {len(pairs)} pairs of runs that differ only" in text
    assert (
        f"so its peak use in tokens is higher in {len(pairs) - len(lower)} of the "
        f"{len(pairs)} pairs."
    ) in text
    # The one exception: a tight cache, where the peaks are near its size.
    ((narrow, wide),) = lower
    assert narrow["workload"] == "multi-turn-chat"
    assert (
        f"In multi-turn chat at {narrow['cache_tokens']} tokens, the peak is "
        f"{wide['peak_used_tokens']} tokens at block size {large} and "
        f"{narrow['peak_used_tokens']} tokens at block size {small}."
    ) in text


def ms(value):
    return decimal_text(value * 1000, 3)


def test_the_model_tables_are_the_model_cells(cells):
    expected = []
    for device in ("a100-sxm4-80gb", "h100-sxm5-80gb"):
        rows = []
        for cell in cells:
            if cell.device != device:
                continue
            nvlink, infiniband = cell.link("nvlink"), cell.link("infiniband")
            rows.append(
                [
                    str(cell.prompt_tokens),
                    str(cell.output_tokens),
                    ms(cell.prefill_seconds),
                    ms(cell.decode_seconds),
                    ms(cell.colocated_seconds),
                    ms(cell.interference_removed_seconds),
                    ms(nvlink.kv_move_seconds),
                    nvlink.verdict,
                    ms(infiniband.kv_move_seconds),
                    decimal_text(infiniband.link_share, 3),
                    infiniband.verdict,
                    decimal_text(cell.prefill_gpus, 2),
                ]
            )
        expected.append(rows)

    assert tables(MODEL_HEADER) == expected


def test_the_model_findings_hold_in_every_cell(cells):
    text = flat(guide())

    for cell in cells:
        mapping = cell.to_mapping()
        assert (mapping["prefill_bound"], mapping["decode_bound"]) == (
            "compute",
            "memory",
        )
    most = max(cell.prefill_gpus for cell in cells if cell.device == "a100-sxm4-80gb")
    assert round(most) == 25 and "up to 25 on the A100" in text
    for cell in cells:
        if cell.prompt_tokens != 4096:
            continue
        for link in cell.links:
            even = link.break_even_bytes_per_second
            assert even is None or even < 10**9
    assert "the break-even link rate is below 1 GB/s" in text
    # "Where disaggregation removes any time, the KV move costs much less."
    for cell in cells:
        if cell.interference_removed_seconds > 0:
            for link in cell.links:
                assert cell.interference_removed_seconds > 30 * link.kv_move_seconds
    colocated = {
        device: sum(
            cell.link("nvlink").verdict == "colocate"
            for cell in cells
            if cell.device == device
        )
        for device in ("a100-sxm4-80gb", "h100-sxm5-80gb")
    }
    assert colocated["h100-sxm5-80gb"] > colocated["a100-sxm4-80gb"]
    assert "it colocates in more cells" in text
    assert "half a request joins in each step" in text
    assert all(
        cell.arrivals_per_step == Fraction(1, 2)
        for cell in cells
        if cell.output_tokens == 32
    )


def test_the_limits_hedge_the_prefill_times_as_the_count_allows(cells):
    plan = load_inputs(CONFIG, ROOT / "config")[0].plan
    shape = {
        "parameter_count": plan.parameter_count,
        "layers": plan.layers,
        "query_heads": plan.query_heads,
        "head_dim": plan.head_dim,
    }
    longest = CONFIG.disaggregation.prompt_tokens[-1]
    work = estimate_prefill_work(**shape, sequence_tokens=longest, batch_size=1)
    # A causal mask skips about half of the P x P attention pairs.
    saved = Fraction(work.attention_flops, 2 * work.total_flops)
    text = flat(guide())

    # Prefill is compute-bound in every cell, so less work takes less time,
    # and the counted prefill time is not a lower bound for a causal kernel.
    assert all(
        cell.prefill_compute_seconds > cell.prefill_memory_seconds for cell in cells
    )
    assert "Thus each time is a lower bound." not in text
    assert "Thus each time is a lower bound for the work" not in text
    assert (
        "Thus each prefill, decode step, colocated step and KV move time is a lower "
        "bound for the work that the model counts. The interference removed is a "
        "difference of two such bounds, so it is not a bound."
    ) in text

    def interference(cell, compute=1, memory=1):
        # The removed time at a share of the declared compute and bandwidth.
        decode_memory = cell.decode_memory_seconds / memory
        colocated = max(cell.colocated_compute_seconds / compute, decode_memory)
        decode = max(cell.decode_compute_seconds / compute, decode_memory)
        return cell.output_tokens * (colocated - decode)

    assert all(interference(c) == c.interference_removed_seconds for c in cells)
    # Half the compute adds interference; 70 percent of the bandwidth removes
    # all of it from a cell where the KV move costs less at the declared peaks.
    half = Fraction(1, 2)
    assert any(
        interference(c, compute=half) > c.interference_removed_seconds for c in cells
    )
    slow = Fraction(7, 10)
    assert any(
        c.link("nvlink").verdict == "disaggregate" and interference(c, memory=slow) == 0
        for c in cells
    )
    assert "A lower kernel efficiency can make it larger or smaller" in text
    assert (
        f"At {longest} prompt tokens, a causal kernel does about "
        f"{round(100 * saved)} percent less prefill work."
    ) in text


def test_the_declared_input_table_is_the_config(cells):
    inputs, _ = load_inputs(CONFIG, ROOT / "config")
    expected = []
    for device, system in inputs.pairs:
        path = device.path("bf16")
        listed = Fraction(str(path.listed_tflops.value))
        dense = path.dense_tflops
        peak = (
            f"{listed} / 2 = {decimal_text(dense, 1).rstrip('0').rstrip('.')} TFLOP/s"
            if path.with_sparsity
            else f"{listed} TFLOP/s"
        )
        links = system.nvlink_links_per_gpu
        rate = system.inputs["nvlink_link_gb_per_second_each_direction"].value
        port = system.inputs["port_gbit_per_second"].value
        port_gb = system.port_bytes_per_second / 10**9
        name = device.name
        nvlink_source = system.inputs["nvlink_link_gb_per_second_each_direction"]
        expected += [
            [name, "Dense bf16 peak", peak, f"Day 82, {path.listed_tflops.source}"],
            [
                name,
                "Memory bandwidth",
                f"{device.memory_bandwidth.value} GB/s",
                f"Day 82, {device.memory_bandwidth.source}",
            ],
            [
                name,
                "NVLink rate of one GPU in one direction",
                f"{links} links x {rate} GB/s = "
                f"{system.nvlink_bytes_per_second / 10**9} GB/s",
                f"Day 83, {nvlink_source.source}",
            ],
            [
                name,
                f"One {system.infiniband_rate} InfiniBand port",
                f"{port} Gb/s = {port_gb} GB/s",
                f"Day 83, {system.inputs['port_gbit_per_second'].source}",
            ],
        ]
    latency = inputs.links.latency
    expected += [
        [
            "Both",
            "NVLink step latency",
            f"{latency.nvlink_step_microseconds.value} us",
            f"Day 83, {latency.nvlink_step_microseconds.source}",
        ],
        [
            "Both",
            "Network step latency",
            f"{latency.network_step_microseconds.value} us",
            f"Day 83, {latency.network_step_microseconds.source}",
        ],
    ]

    assert tables("| GPU | Input | Value | Config and source key |") == [expected]
    plan = inputs.plan
    text = flat(guide())
    assert f"`b = {plan.kv_layout.bytes_per_token_per_sequence}` KV bytes" in text
    assert f"`D = {CONFIG.disaggregation.decode_streams}`" in text


def test_the_guide_cites_the_pages_and_states_the_boundary():
    text = flat(guide())

    for key in ("vllm-prefix-caching", "vllm-disagg-prefill"):
        assert CONFIG.source(key).url in text
    assert "commit 155488d8" in text
    for words in (
        "Ajay must still watch both talks.",
        'Ajay must still watch "Disaggregated Prefill and KV Cache Storage in vLLM".',
        'Ajay must still watch "Advanced Techniques for Maximizing vLLM Performance".',
        "Ajay must still start a real vLLM server and load-test it.",
        "This lab records none of them.",
        "No vLLM server, model, tokenizer or GPU ran for this lab.",
        "It is not a measurement.",
        '"Disaggregated prefill DOES NOT improve throughput."',
    ):
        assert words in text
    assert "/Users/" not in guide()


def test_the_guide_names_where_the_lab_keeps_each_structure_of_the_page():
    manager = KVCacheManager(4, 2)
    manager.admit("r0", (1, 2, 3))
    text = flat(guide())

    # The page's fourth structure maps a request to its blocks. The pool has no
    # requests: the cache keeps that map as the block table of each request.
    assert manager.block_table("r0") == (0, 1)
    assert not hasattr(manager.pool, "block_table")
    assert "keeps the same four" not in text
    assert "4. A map from each request to its blocks." in text
    assert (
        "The pool in `prefix_cache_blocks` keeps the first three structures. The "
        "cache in `prefix_cache_lifecycle` keeps the fourth as the block table of "
        "each live request."
    ) in text


def test_the_run_rule_lets_a_later_chat_turn_start_first(monkeypatch):
    grid = CONFIG.grid
    order = []
    admit = KVCacheManager.admit

    def record(self, request_id, prompt):
        order.append(request_id)
        return admit(self, request_id, prompt)

    monkeypatch.setattr(KVCacheManager, "admit", record)
    runs = {}
    for workload in grid.workloads:
        requests = workload.build(grid.seed, grid.vocab_size)
        order.clear()
        run_workload(
            requests,
            workload=workload.name,
            block_size=grid.block_sizes[0],
            cache_tokens=grid.cache_tokens[-1],
            max_running=grid.max_running,
        )
        runs[workload.name] = (list(order), [spec.request_id for spec in requests])
    text = flat(guide())

    # Only a chat turn waits for an earlier request, so only chat runs out of
    # arrival order: a later turn starts while an earlier turn still waits.
    for name, (admitted, arrival) in runs.items():
        assert sorted(admitted) == sorted(arrival)
        assert (admitted == arrival) == (name != "multi-turn-chat")
    # Some turn starts just before a lower turn of another conversation.
    turns = [int(name.rsplit("-", 1)[1]) for name in runs["multi-turn-chat"][0]]
    assert any(first > second for first, second in zip(turns, turns[1:]))
    assert "admits requests in arrival order" not in text
    assert (
        "A chat turn may start only after the previous turn of its conversation "
        "finishes. Thus a later turn of one conversation can start before an "
        "earlier turn of another."
    ) in text
    assert f"up to {grid.max_running} running requests" in text
