"""The collective half of the Day 83 README section and the progress row.

Each README command must be a guide command, and each README row of the
model table must be a row of the guide table, which the guide tests recompute
from the model. The progress row must keep the lectures and the learner's
own work pending. This module needs NumPy only, as its CI job does.
"""

import re
import shlex
import tomllib
from pathlib import Path

from ai_journey import collective_cli
from ai_journey.collective_config import load_config

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Simulate ring and tree all-reduce and time gloo on one CPU\n"
GUIDE = "docs/collective-allreduce-lab.md"
PINNED = Path("config/day-83-collective-model.json")
REPORT = Path("/tmp/day-83-collective-model.json")
COMMAND = "ai-journey-collective"
STARTS = [["python", "-m", collective_cli.__name__], [COMMAND]]
TABLE = (
    "| System | Nodes | Ranks | Bytes | Ring time | Ring busbw | Double tree time "
    "| Double tree busbw | Faster |"
)
# Each README sentence, with the guide sentence that states the same figure.
FIGURES = (
    (
        "In this model, the double tree is faster at 1 KiB for every placement, "
        "and the ring is faster at 1 GiB for every placement.",
    )
    * 2,
    (
        "For one A100 node at 1 GiB, the ring shows 299.6 GB/s, near the 300 GB/s "
        "of NVLink.",
    )
    * 2,
    (
        "For 16 A100 nodes, the ring shows 187.9 GB/s against the 200 GB/s of the "
        "eight HDR ports.",
    )
    * 2,
    (
        "For one A100 node, the double tree takes less time than the ring below "
        "443,077 bytes.",
        "| a100-nvswitch-hdr | 1 | 8 | 443077 | 432.7 |",
    ),
    (
        "One node of 8 GPUs gets the NVLink latency of 0.6 us.",
        "One node of 8 GPUs: alpha is 0.6 us.",
    ),
    (
        "Two to 16 nodes get the network latency of 2.7 us.",
        "N nodes, for N from 2 to 16: alpha is 2.7 us.",
    ),
)


def readme_section():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    return readme.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return (ROOT / GUIDE).read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def commands(text):
    """Each command of the lab in the bash blocks of ``text``, after its start."""

    found = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            for start in STARTS:
                for index in range(len(words)):
                    if words[index : index + len(start)] == start:
                        found.append(words[index + len(start) :])
    return found


def rows(text, header):
    lines = text.splitlines()
    found = []
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("|"):
            break
        found.append([cell.strip() for cell in line.strip("|").split("|")])
    return found


def test_each_readme_command_is_a_guide_command_and_chains():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = commands(readme_section())

    assert project["project"]["scripts"][COMMAND] == "ai_journey.collective_cli:main"
    assert readme and all(argv in commands(guide()) for argv in readme)
    simulate, model, verify = (
        collective_cli.build_parser().parse_args(argv) for argv in readme
    )
    assert (simulate.command, model.command, verify.command) == (
        "simulate",
        "model",
        "verify",
    )
    assert (simulate.algorithm, simulate.ranks, simulate.elements) == ("ring", 4, 10)
    assert model.config == verify.config == PINNED
    assert verify.report == model.output == REPORT


def test_the_readme_model_table_holds_rows_of_the_guide_table():
    readme = rows(readme_section(), TABLE)
    guide_rows = rows(guide(), TABLE)
    config = load_config(ROOT / PINNED)

    assert readme and all(row in guide_rows for row in readme)
    # Both systems, one node and the largest node count, at 1 KiB, 1 MiB, 1 GiB.
    systems = [system.key for system in config.systems]
    assert {row[0] for row in readme} == set(systems)
    assert {row[1] for row in readme} == {"1", str(max(config.node_counts))}
    assert {row[3] for row in readme} == {"1024", "1048576", "1073741824"}
    assert len(readme) == len(systems) * 2 * 3
    assert "This table is a model of declared inputs, not a measurement." in flat(
        readme_section()
    )


def test_each_readme_figure_is_the_value_its_guide_states():
    section = flat(readme_section())
    text = flat(guide())

    for mine, stated in FIGURES:
        assert mine in section, mine
        assert stated in text, stated


def test_readme_states_the_ci_job_and_boundary_of_the_collective_lab():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "the collective lab times nothing, and its table is a model.",
        "The config declares the NVLink, NVSwitch and InfiniBand values as model "
        "inputs, with a source for each.",
        "The labs used no NCCL, no GPU, no NVLink, no NVSwitch and no InfiniBand, "
        "and they ran on one host only.",
        "CI job `collective-model-contracts` runs the collective tests with NumPy "
        "and without torch.",
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs on 2026-12-06.",
        "Ajay must still watch GPU MODE Lecture 17 and the NCCL talk.",
        "Ajay must still run nccl-tests on a rented multi-GPU host",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  collective-model-contracts:\n" in workflow
    codes = (
        collective_cli.EXIT_OK,
        collective_cli.EXIT_REJECTED,
        collective_cli.EXIT_INVALID,
    )
    assert codes == (0, 1, 2)
    assert "so they never exit 3." in section
    assert "this lab never returns 3" in flat(guide())


def test_the_day_83_row_keeps_the_lectures_and_nccl_tests_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 83 |")]
    _, code, lecture, manual = [cell.strip() for cell in row.strip("|").split("|")]
    (updated,) = [line for line in progress.splitlines() if line.startswith("Last ")]

    for part in (
        "Exact NumPy step simulators of the ring, binary tree and double binary "
        "tree all-reduce for 2 to 16 ranks present.",
        "Checks of every rank against numpy.sum, and of the steps and critical path "
        "bytes against closed forms, present.",
        "a declared A100 and H100 alpha-beta model for 1 to 16 nodes",
        "Sealed reports, independent verifiers, installed commands, and CI gates "
        "present.",
        "No NCCL, GPU, NVLink, NVSwitch or InfiniBand measurement present.",
    ):
        assert part in code, part
    assert lecture == (
        "GPU MODE Lecture 17 and the NCCL talk pending user confirmation"
    )
    assert manual.startswith("nccl-tests on a rented multi-GPU host pending.")
    assert manual.endswith(" pending")
    assert updated.removeprefix("Last updated: ") >= "2026-11-27"
