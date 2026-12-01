"""Tests that the Day 86 guide states what the block manager, the runs and the model hold."""

import re
import shlex
from fractions import Fraction
from pathlib import Path

import pytest
import test_paged_kv_blocks
import test_paged_kv_preemption
import test_paged_kv_verify

from ai_journey import paged_kv_cli
from ai_journey.matmul_model_traffic import decimal_text
from ai_journey.paged_kv_config import load_config
from ai_journey.paged_kv_examples import (
    FIGURE_6,
    FIGURE_8,
    FIGURE_9,
    PREEMPT_RECOMPUTE,
    PREEMPT_SWAP,
    run_example,
)
from ai_journey.paged_kv_report import SIMULATION_RUNS, build_report
from ai_journey.paged_kv_waste import derivation, figure_3, waste_table

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/paged-kv-cache-lab.md"
CONFIG_PATH = ROOT / "config/day-86-paged-kv.json"
CONFIG = load_config(CONFIG_PATH)
COMMAND = ["python", "-m", "ai_journey.paged_kv_cli"]


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def table_rows(header, occurrence=0):
    lines = guide().splitlines()
    start = -1
    for _ in range(occurrence + 1):
        start = lines.index(header, start + 1)
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


@pytest.fixture(scope="module")
def report():
    return build_report(CONFIG)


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
        "simulate",
        "waste",
        "verify",
    ]
    for words in commands:
        paged_kv_cli.build_parser().parse_args(words)
        if "--config" in words:
            assert (ROOT / words[words.index("--config") + 1]).is_file()
    assert f"`{paged_kv_cli.PROG}`" in guide()


def cell(table):
    return ", ".join(
        f"{entry['logical']} to {entry['physical']} ({entry['filled']})"
        for entry in table["entries"]
    )


def test_the_figure_6_table_is_the_simulator_output():
    _, steps = run_example(FIGURE_6)
    expected = []
    for step in steps:
        operation = step["operation"]
        words = " ".join(operation["words"])
        expected.append(
            [
                str(step["step"]),
                f'{operation["kind"]} "{words}"',
                cell(step["tables"][0]),
            ]
        )

    assert table_rows("| Step | Operation | Block table of A |") == expected


def test_the_figure_8_table_is_the_simulator_output():
    _, steps = run_example(FIGURE_8)
    rows = table_rows("| Step | Operation | Block table of A1 | Block table of A2 |")

    assert [row[0] for row in rows] == ["0", "1", "2"]
    for row, step in zip(rows, steps):
        assert row[2:] == [cell(table) for table in step["tables"]]
    assert steps[1]["result"]["copied_from"] == 1
    assert steps[1]["result"]["allocated"] == 3


def test_the_figure_9_and_preemption_facts_are_the_simulator_output():
    manager, steps = run_example(FIGURE_9)
    freed = [step["result"] for step in steps if step["operation"]["kind"] == "free"]
    text = flat(guide())

    assert freed == [[5], [2, 4, 8]]
    assert "Their free calls return blocks 5, 2, 4 and 8 to the free list." in text
    assert "take blocks 9, 10, 11 and 12 as their fifth blocks" in text
    assert manager.sharing() == (9, 20)
    assert "Here the saving is 11 / 20 = 55%." in text

    _, swap = run_example(PREEMPT_SWAP)
    assert swap[7]["result"] == [[2, 0], [4, 1], [3, 2]]
    assert swap[10]["result"] == [[0, 4], [1, 3], [2, 0]]
    assert "Its distinct blocks 2, 4 and 3 go to CPU blocks 0, 1 and 2." in text
    assert "step 10 moves B to GPU blocks 4, 3 and 0." in text
    _, recompute = run_example(PREEMPT_RECOMPUTE)
    assert recompute[7]["result"] == [2, 3, 4]
    assert recompute[10]["result"] == [3, 4, 0]
    assert "Step 10 stores them again in blocks 3, 4 and 0." in text


def percent(mapping):
    return decimal_text(Fraction(mapping["numerator"], mapping["denominator"]) * 100, 2)


def test_the_runs_table_is_the_report(report):
    header = (
        "| Length set | Requests | Mode | Steps | Preemptions | Blocks moved to the CPU "
        "| Tokens recomputed | Peak CPU blocks | Filled share of allocated slots |"
    )
    expected = [
        [
            run["set"],
            str(run["requests"]),
            run["mode"],
            str(run["summary"]["steps"]),
            str(run["summary"]["swap_outs"] + run["summary"]["recomputes"]),
            str(run["summary"]["swapped_out_blocks"]),
            str(run["summary"]["recomputed_tokens"]),
            str(run["summary"]["peak_cpu_blocks"]),
            percent(run["slot_utilization"]) + "%",
        ]
        for run in report["simulation"]["runs"]
    ]

    assert table_rows(header) == expected
    assert report["summary"]["verified_sequences"] == 1216
    assert "exact tokens of all 1,216 sequences" in flat(guide())
    assert f"{report['simulation']['gpu_blocks']} GPU blocks" in guide()


def test_the_guide_names_the_draws_that_the_report_runs_need():
    (sharegpt, first), (alpaca, second) = SIMULATION_RUNS
    text = flat(guide())

    assert (sharegpt, alpaca) == ("sharegpt-synthetic", "alpaca-synthetic")
    assert (
        f"The runs take the first {first} ShareGPT and the first {second} Alpaca "
        "draws."
    ) in text
    assert "If the config draws fewer requests, `waste --output` builds no report" in (
        text
    )


def test_the_guide_states_what_the_reserve_and_the_cpu_pool_do_not_promise(report):
    text = flat(guide())

    # test_paged_kv_scheduler replays both cases on small pools.
    assert "so a group can still be preempted at its first decode step." in text
    assert "because section 4.5 bounds the swap space" not in text
    assert "The rules of this lab do not give that bound." in text
    assert "so a CPU pool of the same size can run out" in text
    peak = report["summary"]["peak_cpu_blocks"]
    assert peak == max(
        run["summary"]["peak_cpu_blocks"] for run in report["simulation"]["runs"]
    )
    assert f"The four runs use at most {peak} CPU blocks." in text


def test_the_derivation_and_units_are_the_model():
    steps = derivation(CONFIG)
    text = flat(guide())

    assert "x 40 layers x 40 heads x 128 x 2 bytes = 819,200 bytes." in text
    assert "The result is 800 KiB" in text
    assert "2048 x 819,200 = 1,677,721,600 bytes, which is 1.5625 GiB." in text
    assert "12 GiB = 12,884,901,888 bytes. It holds 15,728 slots" in text
    assert "would hold only 14,648 slots" in text
    assert 12 * 10**9 // 819_200 == 14_648
    assert table_rows("| Scheme | Unit bytes | Units in 12 GiB | External bytes |") == [
        [
            unit["scheme"],
            str(unit["unit_bytes"]),
            str(unit["units"]),
            str(unit["external_bytes"]),
        ]
        for unit in steps["units"]
    ]
    assert table_rows(
        "| Request | Prompt | Output | Chunk | Used | Reserved | Internal |"
    ) == [
        [
            row["request"],
            str(row["prompt_tokens"]),
            str(row["output_tokens"]),
            str(row["chunk_tokens"]),
            str(row["used"]),
            str(row["reserved"]),
            str(row["internal"]),
        ]
        for row in figure_3()
    ]


def test_the_waste_table_is_the_model():
    header = (
        "| Length set | Scheme | Batch | Used | Reserved | Internal | External | Free |"
    )
    expected = [
        [row["set"], row["scheme"], str(row["batch"])]
        + [
            percent(row["shares"][name])
            for name in ("used", "reserved", "internal", "external", "free")
        ]
        for row in waste_table(CONFIG)
    ]
    rows = table_rows(header)

    assert rows == expected
    paged = [row for row in rows if row[1].startswith("paged")]
    # Fraction has no format spec before Python 3.12, so sort the cell texts.
    free = sorted((row[7] for row in paged), key=Fraction)
    assert f"Paging leaves {free[0]}% to {free[-1]}% of the budget" in guide()
    first = waste_table(CONFIG)[0]
    sizes = {
        name: decimal_text(
            Fraction(value["numerator"], value["denominator"]) / 2**20, 1
        )
        for name, value in first["average_bytes"].items()
    }
    text = flat(guide())
    assert (first["set"], first["scheme"]) == ("sharegpt-mean", "contiguous-2048")
    assert f"the 7 requests hold {sizes['used']} MiB of tokens on average." in text
    assert (
        f"Internal waste takes {sizes['internal']} MiB of the 12288 MiB budget." in text
    )
    sixteen = [row for row in rows if row[1] == "paged-16"]
    assert max(Fraction(row[4]) + Fraction(row[5]) for row in sixteen) < 10


def test_the_declared_values_table_quotes_the_config():
    rows = table_rows("| Quantity | Model | Declared value of the paper |")
    text = " ".join(" ".join(row) for row in rows)
    batched, usage = CONFIG.references

    for value in (
        batched.values["sharegpt"]["orca_max"],
        batched.values["sharegpt"]["vllm"],
        batched.values["alpaca"]["vllm"],
        usage.values["orca_max"]["token_states"],
        usage.values["orca_max"]["reservation"],
        usage.values["orca_max"]["internal_fragmentation"],
        usage.values["orca_max"]["external_fragmentation_and_others"],
    ):
        assert value in text
    assert [row[1] for row in rows[:3]] == ["7", "30", "196"]
    assert "this lab does not claim that they agree" in flat(guide())


def test_the_test_counts_in_the_guide_are_the_test_counts():
    text = flat(guide())
    blocks = (
        test_paged_kv_blocks.test_random_admit_append_fork_and_free_keep_every_invariant
    )
    preemption = test_paged_kv_preemption.test_random_runs_with_swaps_and_recomputes_keep_every_invariant

    assert len(blocks.pytestmark[0].args[1]) == 40
    assert len(preemption.pytestmark[0].args[1]) == 30
    assert (
        "The tests drive 40 seeded runs of admit, append, fork and free, and 30 seeded"
        in text
    )
    assert (
        f"The tests reseal {len(test_paged_kv_verify.TAMPERS)} changed reports." in text
    )


def test_the_guide_states_the_boundary_and_the_pending_work():
    text = flat(guide())

    for sentence in (
        "It has no NVIDIA GPU, no CUDA and no vLLM.",
        "The lab runs no vLLM server and no PagedAttention kernel.",
        "It computes no attention and times nothing.",
        "Every number from a paper is a declared input.",
        "These values are measurements of the paper's authors. This lab did not measure them.",
        "The date does not record that Ajay read the paper.",
        "Ajay must still read the PagedAttention paper alongside the talk.",
        'Ajay must still watch the SOSP 2023 talk "Efficient Memory Management for '
        'LLM Serving with PagedAttention".',
        'Ajay must still watch the PyTorch talk "vLLM: Easy, Fast, and Cheap LLM '
        'Serving for Everyone" by Woosuk Kwon.',
        "Ajay must still install vLLM and serve a 1B model locally.",
    ):
        assert sentence in text
    for word in ("Claude", "Anthropic", "Co-Authored", "Generated with"):
        assert word not in guide()
