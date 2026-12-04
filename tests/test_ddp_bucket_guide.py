"""The Day 84 guide against the code, its own tables and the recorded report.

The pinned report lives outside the repository, so these tests check that
the guide's tables agree with each other and with the simulator, and that
the guide describes the recorded report of the test suite correctly.
"""

import json
import re
import shlex
from pathlib import Path

from ai_journey import ddp_bucket_cli
from ai_journey.ddp_bucket_config import load_config
from ai_journey.ddp_bucket_models import parameter_specs
from ai_journey.ddp_bucket_report import MEASUREMENT_BOUNDARY
from ai_journey.ddp_bucket_sim import simulate
from test_ddp_bucket_recorded import RECORDED_REPORT_JSON

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "ddp-gradient-bucketing-lab.md"
PINNED = "config/day-84-ddp-bucketing.json"
CLI = ["python", "-m", "ai_journey.ddp_bucket_cli"]


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def documented(text, command):
    found = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            if words[: len(command)] == command:
                found.append(words[len(command) :])
    return found


def table_rows(text, header):
    """The rows of the Markdown table whose header line starts with ``header``."""

    block = text.split(header, 1)[1].split("\n\n", 1)[0]
    return [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in block.splitlines()[1:]
    ]


def median(cell):
    return float(cell.split()[0])


def test_documented_commands_parse_and_use_the_pinned_config():
    text = guide()
    simulate_args, run, verify = (
        ddp_bucket_cli.build_parser().parse_args(argv) for argv in documented(text, CLI)
    )
    assert (simulate_args.command, run.command, verify.command) == (
        "simulate",
        "run",
        "verify",
    )
    assert str(simulate_args.config) == str(run.config) == str(verify.config) == PINNED
    assert verify.report == run.output
    config = load_config(ROOT / PINNED)
    assert f"`{config.sha256}`" in text
    assert f"the program name `{ddp_bucket_cli.PROG}`" in flat(text)


def test_the_worked_example_is_the_simulator_output():
    text = guide()
    config = load_config(ROOT / PINNED)
    specs = parameter_specs("mlp", config.model)
    rows = table_rows(text, "| Index | Parameter | Bytes |\n")
    assert [(int(index), name.strip("`"), int(size)) for index, name, size in rows] == [
        (index, specs[index].name, specs[index].nbytes)
        for index in reversed(range(len(specs)))
    ]
    layouts = table_rows(text, "| Cap | Rebuilt buckets | Bytes of each bucket |\n")
    assert [row[0] for row in layouts] == ["default", "1", "5", "25", "100"]
    for cap_text, buckets, sizes in layouts:
        cap = None if cap_text == "default" else int(cap_text)
        rebuilt = simulate(specs, bucket_cap_mb=cap).rebuilt
        assert buckets == ", ".join(
            " ".join(map(str, bucket.parameters)) for bucket in rebuilt
        )
        assert sizes == ", ".join(str(bucket.size_bytes) for bucket in rebuilt)
    stated = flat(text)
    assert "bucket 0 closes with indices 7, 6, 5 and 4" in stated
    assert "Indices 3, 2, 1 and 0 hold 5251072 bytes" in stated


def test_the_gpt2_facts_follow_from_the_config_and_the_simulator():
    text = flat(guide())
    config = load_config(ROOT / PINNED)
    specs = parameter_specs("gpt2", config.model)
    assert f"It has {sum(spec.numel for spec in specs)} parameters" in text
    assert f"all-reduces {sum(spec.nbytes for spec in specs)} bytes (27.5 MiB)" in text
    counts = {
        cap: len(simulate(specs, bucket_cap_mb=cap).rebuilt) for cap in (1, 5, 25, 100)
    }
    assert counts == {1: 13, 5: 5, 25: 2, 100: 1}
    assert (
        "A 1 MiB cap gives 13 buckets, 5 MiB gives 5, 25 MiB gives 2 and 100 MiB gives 1"
        in text
    )
    first = {
        cap: simulate(specs, bucket_cap_mb=cap).rebuilt[0].size_bytes
        for cap in (None, 25)
    }
    assert f"the default gives a first bucket of {first[None]} bytes" in text
    assert (
        f"An explicit cap of 25 MiB gives a first bucket of {first[25]} bytes" in text
    )


SCALING = "| Cap (MiB) | Buckets | T1 (IQR) | T2 (IQR) | T4 (IQR) | E2 | E4 |\n"
PARTS = (
    "| n | Cap (MiB) | Step | Compute | Exposed | Bucket all-reduce alone | Hidden "
    "| Compute share | Communication share |\n"
)


def test_the_stated_efficiencies_follow_the_timing_tables():
    text = guide()
    strong_rows = table_rows(text.split("### Strong scaling", 1)[1], SCALING)
    weak_rows = table_rows(text.split("### Weak scaling", 1)[1], SCALING)
    for rows, weights in ((strong_rows, (2, 4)), (weak_rows, (1, 1))):
        assert [row[0] for row in rows] == ["1", "5", "25", "100"]
        for row in rows:
            first, second, fourth = (median(cell) for cell in row[2:5])
            assert abs(first / (weights[0] * second) - float(row[5])) <= 0.002
            assert abs(first / (weights[1] * fourth) - float(row[6])) <= 0.002
    first, second, fourth = (median(cell) for cell in strong_rows[0][2:5])
    assert f"so the speedup is {first / second:.2f}" in flat(text)
    assert f"a speedup of {first / fourth:.2f}" in flat(text)
    # The stated speedups hold only for the caps that the table shows them for.
    faster = [row[0] for row in strong_rows if median(row[3]) < median(row[2])]
    assert faster == ["1", "5"]
    assert all(median(row[4]) > median(row[2]) for row in strong_rows)
    for claim in (
        "With a 1 MiB or a 5 MiB cap, two ranks were only a little faster than one",
        "With a 25 MiB or a 100 MiB cap, two ranks were slower than one rank.",
        "Four ranks were slower than one rank with each cap.",
    ):
        assert claim in flat(text), claim


def test_the_parts_table_adds_up():
    text = guide()
    rows = table_rows(text, PARTS)
    strong = {
        (row[0], world): median(row[index])
        for row in table_rows(text.split("### Strong scaling", 1)[1], SCALING)
        for world, index in (("1", 2), ("2", 3), ("4", 4))
    }
    assert len(rows) == 5
    for world, cap, step, compute, exposed, alone, hidden, share, other in rows:
        step, compute, exposed, alone, hidden = map(
            float, (step, compute, exposed, alone, hidden)
        )
        assert step == strong[(cap, world)]
        assert abs(step - compute - exposed) <= 0.011
        assert abs(alone - exposed - hidden) <= 0.011
        first = strong[(cap, "1")]
        assert abs(int(world) * compute / first - float(share)) <= 0.002
        assert abs(int(world) * exposed / first - float(other)) <= 0.002
    efficiency = table_rows(text.split("### Strong scaling", 1)[1], SCALING)[0][6]
    share, other = (float(cell) for cell in rows[2][7:9])
    assert rows[2][:2] == ["4", "1"]
    assert (
        f"the efficiency is {efficiency}, and 1 / {efficiency} is "
        f"{share + other:.2f}. That is {share:.2f} for compute and {other:.2f} "
        "for communication"
    ) in flat(text)


def test_the_guide_describes_the_recorded_report_of_the_test_suite():
    text = flat(guide())
    recorded = json.loads(RECORDED_REPORT_JSON)
    assert "The run started on 2026-11-28 at 12:51 IST." in text
    assert recorded["summary"]["check_cases"] == 12
    assert "Its 12 check cases matched the simulator." in text
    assert recorded["config"]["scaling"]["world_sizes"] == [1, 2]
    assert recorded["config"]["scaling"]["bucket_caps_mb"] == [1, 25]


def test_the_guide_keeps_the_boundary_and_the_learner_work_honest():
    text = flat(guide())
    for phrase in (
        "Ajay must still watch both talks.",
        "This guide does not summarize the talks",
        "Ajay must still train with DDP on 2 GPUs and measure the efficiency there.",
        "No GPU, CUDA, NCCL, NVLink, InfiniBand or second host ran.",
        "A loaded host makes these scaling numbers worse and noisier.",
        "These numbers do not predict GPU, NCCL, multi-node or production DDP",
        "It cannot prove that the host measured a timing",
        "- 3: this host cannot run the lab",
        "`ddp_bucket_measurement=`",
        "`ddp_bucket_synthetic_load_averages=`",
        "`cpu_gloo_measurement`",
        "A local step runs under `no_sync`, so it has no communication",
        "(`forward_sync_buffers=False`)",
    ):
        assert phrase in text, phrase
    assert MEASUREMENT_BOUNDARY["gpu_used"] is False
    assert MEASUREMENT_BOUNDARY["nccl_used"] is False
    for claim in ("NCCL ran", "on the GPUs we", "ran on an NVIDIA", "Ajay watched"):
        assert claim not in text, claim
    prose = re.sub(r"```.*?```|`[^`]*`", "", guide(), flags=re.DOTALL)
    assert ";" not in prose
