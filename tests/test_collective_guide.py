"""Tests that the Day 83 guide states what the simulator, the model and the config hold."""

import re
import shlex
from fractions import Fraction
from pathlib import Path

import test_collective_verify

from ai_journey import collective_cli
from ai_journey.collective_config import load_config
from ai_journey.collective_cost import (
    AlphaBeta,
    bandwidth_coefficient,
    crossover,
    fanout_sum,
    latency_steps,
)
from ai_journey.collective_double_tree import double_tree_schedule
from ai_journey.collective_metrics import gigabytes
from ai_journey.collective_report import DIGEST_FIELD, build_report, seal_report
from ai_journey.collective_ring import ring_schedule
from ai_journey.collective_schedule import MAX_RANKS
from ai_journey.collective_topology import fastest, placements, predict_message
from ai_journey.matmul_model_traffic import decimal_text

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/collective-allreduce-lab.md"
CONFIG_PATH = ROOT / "config/day-83-collective-model.json"
CONFIG = load_config(CONFIG_PATH)
COMMAND = ["python", "-m", "ai_journey.collective_cli"]
SIZES = (1024, 1 << 20, 1 << 30)


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def table_rows(header):
    lines = guide().splitlines()
    start = lines.index(header) + 2
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def test_every_documented_command_parses_and_names_the_config():
    commands = []
    for block in re.findall(r"```bash\n(.*?)```", guide(), flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            for start in range(len(words)):
                if words[start : start + len(COMMAND)] == COMMAND:
                    commands.append(words[start + len(COMMAND) :])

    assert [words[0] for words in commands] == ["simulate", "model", "verify"]
    for words in commands:
        collective_cli.build_parser().parse_args(words)
        if "--config" in words:
            assert (ROOT / words[words.index("--config") + 1]).is_file()
    assert f"`{collective_cli.PROG}`" in guide()


def step_table(schedule):
    return [
        [
            str(step["step"]),
            step["phase"].replace("_", "-"),
            ", ".join(
                f"{item['source']} to {item['destination']}: chunk {item['chunk']}"
                for item in step["transfers"]
            ),
            str(step["critical_bytes"]),
        ]
        for step in schedule.steps_mapping()
    ]


def test_the_worked_examples_are_the_simulator_output():
    header = "| Step | Phase | Transfers, sender to receiver | Critical bytes |"
    lines = guide().splitlines()
    first = lines.index(header)
    second = lines.index(header, first + 1)
    ring = table_rows(header)
    double = []
    for line in lines[second + 2 :]:
        if not line.startswith("|"):
            break
        double.append([cell.strip() for cell in line.strip("|").split("|")])

    assert ring == step_table(ring_schedule(4, 10))
    assert double == step_table(double_tree_schedule(4, 10))
    assert ring_schedule(4, 10).counts().critical_bytes == 72
    assert double_tree_schedule(4, 10).counts().critical_bytes == 120
    text = flat(guide())
    assert "6 x 12 = 72 critical path bytes" in text
    assert "4 steps and 120 critical path bytes" in text


def fraction_text(value):
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def test_the_coefficient_table_is_the_cost_model():
    header = (
        "| n | Ring steps | Ring c | Tree steps | Tree c | Double tree steps | "
        "Double tree c | F(n) |"
    )
    expected = []
    for ranks in (2, 3, 4, 5, 8, 9, 16):
        row = [str(ranks)]
        for algorithm in ("ring", "tree", "double_tree"):
            row += [
                str(latency_steps(algorithm, ranks)),
                fraction_text(bandwidth_coefficient(algorithm, ranks)),
            ]
        expected.append([*row, str(fanout_sum(ranks))])

    assert table_rows(header) == expected


def test_the_declared_input_table_is_the_config():
    labels = {
        "GPUs per node": "gpus_per_node",
        "NVLink links per GPU": "nvlink_links_per_gpu",
        "Rate of one NVLink link in each direction": (
            "nvlink_link_gb_per_second_each_direction"
        ),
        "NVLink rate of one GPU, both directions": "nvlink_gpu_gb_per_second",
        "NVSwitch GPU-to-GPU rate": "nvswitch_gpu_to_gpu_gb_per_second",
        "HDR InfiniBand 4x port rate": "port_gbit_per_second",
        "NDR InfiniBand 4x port rate": "port_gbit_per_second",
        "InfiniBand ports per node": "ports_per_node",
    }
    systems = {"A100": CONFIG.systems[0], "H100": CONFIG.systems[1]}
    rows = table_rows("| System | Input | Value | Source |")

    assert len(rows) == 16
    for system, label, value, _ in rows:
        number = value.split()[0]
        if system == "Both":
            latency = CONFIG.latency
            item = (
                latency.nvlink_step_microseconds
                if "NVLink" in label
                else latency.network_step_microseconds
            )
        else:
            item = systems[system].inputs[labels[label]]
        assert str(item.value) == number, (system, label)


def test_the_prediction_table_is_the_model():
    header = (
        "| System | Nodes | Ranks | Bytes | Ring time | Ring busbw | "
        "Double tree time | Double tree busbw | Faster |"
    )
    expected = []
    for where in placements(CONFIG):
        for size in SIZES:
            predictions = predict_message(where, size, CONFIG.element_bytes)
            ring, _, double = predictions
            expected.append(
                [
                    where.system,
                    str(where.nodes),
                    str(where.ranks),
                    str(size),
                    decimal_text(ring.seconds * 10**6, 1),
                    decimal_text(gigabytes(ring.busbw), 1),
                    decimal_text(double.seconds * 10**6, 1),
                    decimal_text(gigabytes(double.busbw), 1),
                    fastest(predictions).algorithm,
                ]
            )

    assert table_rows(header) == expected


def test_the_crossover_table_is_the_model():
    header = "| System | Nodes | Ranks | Crossover bytes | Crossover KiB |"
    expected = []
    for where in placements(CONFIG):
        size = crossover(where.ranks, where.model).message_bytes
        expected.append(
            [
                where.system,
                str(where.nodes),
                str(where.ranks),
                str(round(size)),
                decimal_text(size / 1024, 1),
            ]
        )

    assert table_rows(header) == expected


def test_the_quoted_numbers_come_from_the_code():
    text = flat(guide())
    one_node = AlphaBeta.from_link(Fraction(3, 5), Fraction(300))
    point = crossover(8, one_node).message_bytes
    a100 = list(placements(CONFIG))
    one, sixteen = a100[0], a100[4]

    assert (
        f"about {round(point):,} bytes or {decimal_text(point / 1024, 1)} KiB" in text
    )
    ring_one = predict_message(one, 1 << 30, 4)[0]
    ring_sixteen = predict_message(sixteen, 1 << 30, 4)[0]
    assert f"ring shows {decimal_text(gigabytes(ring_one.busbw), 1)} GB/s" in text
    assert f"ring shows {decimal_text(gigabytes(ring_sixteen.busbw), 1)} GB/s" in text
    tampers = [
        name for name in dir(test_collective_verify) if name.startswith("tamper_")
    ]
    assert f"The tests reseal {len(tampers)} tampered reports" in text
    assert "315 checked runs" in text


def test_the_nccl_ring_rule_charges_the_network_overhead_between_nodes():
    # NCCL v2.29.7-1 tuning.cc, ring branch: for nNodes > 1 it sets
    # intraLat = max(intraLat, netOverhead), and getNetOverhead returns 1.0
    # or 2.0 by default. So between nodes, no ring step costs only the
    # 0.6 us NVLink latency.
    text = flat(guide())
    ranks, nodes = 128, 16
    inter = 2 * (nodes - 1)
    nvlink, network = Fraction(3, 5), Fraction(27, 10)
    for overhead in (1, 2):
        intra = max(nvlink, Fraction(overhead))
        nccl = (2 * (ranks - 1) - inter) * intra + inter * network
        assert f"224 x {overhead} + 30 x 2.7 = {decimal_text(nccl, 1)} us" in text
    assert "224 x 0.6" not in text and "215.4" not in text
    model = 2 * (ranks - 1) * network
    assert f"254 x 2.7 = {decimal_text(model, 1)} us" in text


def test_the_guide_does_not_call_the_tree_latency_optimal():
    # test_collective_cost runs a one-step direct schedule that passes the
    # numpy.sum check, so no tree is latency-optimal in this step model.
    text = flat(guide())

    assert "tree is latency-optimal" not in text
    assert "In this step model, the tree is not latency-optimal." in text
    assert "a direct schedule needs 1 step" in text


def test_the_guide_reads_the_blog_volume_per_phase():
    # "half of the data twice" is S per phase. test_collective_double_tree
    # holds each phase to two halves, so the whole double tree moves 2S.
    text = flat(guide())

    assert "The simulator agrees on the volume." not in text
    assert "The simulator agrees in each phase, reduce or broadcast" in text


def test_the_guide_counts_the_transfers_as_nccl_tests_does():
    # PERFORMANCE.md: n - 1 additions and n assignments, and every step is on
    # a different rank except potentially one, so 2(n - 1) transfers.
    text = flat(guide())

    assert "n assignments, so 2(n - 1) transfers" not in text
    assert "Each operation needs one transfer, except one assignment at most" in text


def test_the_guide_states_where_each_tamper_fails():
    cases = dict(
        next(
            mark.args[1]
            for mark in (
                test_collective_verify.test_a_resealed_tampered_report_fails_verification
            ).pytestmark
            if mark.name == "parametrize"
        )
    )
    text = flat(guide())

    # A valid config change fails where its first computed effect shows.
    assert cases[test_collective_verify.tamper_config_value].startswith(
        r"prediction\.placements"
    )
    assert "fails at the field that the test changes" not in text
    assert "Each report fails at the field that the test names." in text
    assert (
        "That report fails at the first prediction row that depends on the value."
        in text
    )


def test_the_guide_names_the_rank_counts_that_the_simulator_checks():
    text = flat(guide())

    assert MAX_RANKS == 64 and max(where.ranks for where in placements(CONFIG)) == 128
    assert "They also hold for n = 32 and 64, the ranks of 4 and 8 nodes." in text
    assert (
        "The simulator accepts at most 64 ranks, so the 16-node rows of the model "
        "use the closed forms alone." in text
    )


def test_the_guide_pins_the_report_digest():
    report = seal_report(build_report(CONFIG))

    assert f"`{report[DIGEST_FIELD]}`" in guide()


def test_the_guide_states_the_boundary_and_the_pending_work():
    text = flat(guide())

    for phrase in (
        "It has no NVIDIA GPU, no CUDA and no NCCL.",
        "the lab times nothing",
        "This prediction is a model.",
        "Ajay must still watch Lecture 17 and the NCCL talk.",
        "Ajay must still run nccl-tests on a rented multi-GPU host.",
        "This lab does not replace them.",
        "Each value has the status `declared`, and no value is a measurement.",
        "this lab never returns 3",
        "CI run 47670874153 on commit `09ad4e7d` passed that job on 2026-12-06.",
    ):
        assert phrase in text, phrase
    for source in CONFIG.sources:
        assert source.url.startswith("https://")


def test_the_guide_links_pin_the_source_commits():
    # A branch name such as master moves. A commit or a release tag does not.
    links = re.findall(r"<(https://github\.com/NVIDIA/[^>]+)>", guide())

    assert len(links) == 3
    for link in links:
        ref = link.split("/")[6]
        assert re.fullmatch(r"[0-9a-f]{40}|v\d+\.\d+\.\d+-\d+", ref), link
