"""The paged attention half of the Day 86 README section and the progress row.

Each README command must be a guide command, and each README table row must
be a row of the guide table with the same header. Each README sentence with a
number must state the value of its guide sentence. The guide tests hold the
guide to the pinned run. The progress row must keep the talks and the
learner's own vLLM work pending.
"""

import re
import shlex
import tomllib
from pathlib import Path

from ai_journey import metal_paged_cli

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Page the KV cache and time paged attention on the Apple GPU\n"
GUIDE = "docs/metal-paged-attention-lab.md"
PINNED = Path("config/day-86-metal-paged.json")
CEILINGS = Path("/tmp/day-74-gpu-ceilings.json")
REPORT = Path("/tmp/day-86-metal-paged.json")
COMMAND = "ai-journey-metal-paged"
STARTS = [["python", "-m", metal_paged_cli.__name__], [COMMAND]]
TIMES = [
    "Point (B x L, D)",
    "Calls",
    "P1 at 8",
    "P1 at 16",
    "P1 at 32",
    "C1",
    "PyTorch",
]
MEMORY = ["Side", "KV", "Live growth", "Driver growth", "Token slots", "Token share"]
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    ("This run used the pinned config on 2026-12-01 at 17:35 IST.",) * 2,
    (
        "The Day 86 report recorded load averages of 14.76, 20.62 and 19.46 before "
        "the run. It recorded 13.70, 20.20 and 19.33 after the run.",
    )
    * 2,
    (
        "The bandwidth ceiling is 105.37 GB/s, from a Day 74 run on this host.",
        "The bandwidth ceiling is 105.37 GB/s, the median of `stream_read_reduce` "
        "at 256 MiB.",
    ),
    (
        "The verdict was `no_clear_difference` at all 14 points, so the block "
        "table took no time that the 1.1 rule can show.",
        "P1 at 32 tokens and C1 differ only by the table, and the verdict was "
        "`no_clear_difference` at all 14 points.",
    ),
    (
        "The predictions held at 33 of 51 step results.",
        "The predictions held at 33 of 51 step results:",
    ),
    (
        "The memory mix holds 32 sequences with 29379 tokens.",
        "The memory mix draws 32 lengths uniform from 1 to 2048",
        "hold 29379 tokens in total",
    ),
    (
        "By construction, the pools need 0.459, 0.462 and 0.466 of the contiguous "
        "KV bytes at 8, 16 and 32 tokens.",
    )
    * 2,
    (
        "The driver counter grew by 1032 MiB for each side, so it cannot tell the "
        "sides apart.",
        "It grew by 1032 MiB for each side, so it cannot tell the sides apart.",
    ),
)


def readme_section():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    return readme.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return (ROOT / GUIDE).read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def commands(text, starts):
    """Each command of the lab in the bash blocks of ``text``, after its start."""

    found = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            found += [
                words[len(start) :] for start in starts if words[: len(start)] == start
            ]
    return found


def cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def tables(text):
    """Each Markdown table of ``text`` as its header cells and its rows of cells."""

    found = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.strip().splitlines()
        if len(lines) > 2 and all(line.startswith("|") for line in lines):
            found.append((cells(lines[0]), [cells(line) for line in lines[2:]]))
    return found


def test_each_readme_command_is_a_guide_command_and_chains():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = commands(readme_section(), [[COMMAND]])

    assert project["project"]["scripts"][COMMAND] == "ai_journey.metal_paged_cli:main"
    assert readme and all(argv in commands(guide(), STARTS) for argv in readme)
    run, verify = (metal_paged_cli.build_parser().parse_args(argv) for argv in readme)
    assert (run.command, verify.command) == ("run", "verify")
    assert run.config == verify.config == PINNED
    assert run.ceilings == verify.ceilings == CEILINGS
    assert verify.report == run.output == REPORT


def test_each_readme_table_row_is_a_row_of_the_guide_table():
    readme = tables(readme_section())
    guided = tables(guide())

    for header in (TIMES, MEMORY):
        (rows,) = [rows for head, rows in readme if head == header]
        candidates = [found for head, found in guided if head == header]
        assert rows and candidates, header
        assert any(all(row in found for row in rows) for found in candidates), header
    (memory,) = [rows for head, rows in readme if head == MEMORY]
    assert memory == [rows for head, rows in guided if head == MEMORY][0]


def test_each_readme_figure_is_the_value_its_guide_states():
    section = flat(readme_section())
    text = flat(guide())

    for mine, *stated in FIGURES:
        assert mine in section, mine
        for words in stated:
            assert words in text, words


def test_readme_states_the_ci_job_and_boundary_of_the_paged_attention_lab():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "The paged attention numbers are wall-clock timings and allocator readings "
        "of one Apple GPU on one shared host, at the stated load averages.",
        "They are host-specific Apple GPU (Metal) measurements, not portable "
        "figures.",
        "The labs used no vLLM, no CUDA and no NVIDIA GPU.",
        "CI job `metal-paged-contracts` runs the paged attention tests on Linux "
        "with CPU-only torch.",
        "It requires the installed `run` command to exit 3 and write no report, and "
        "it verifies the recorded report.",
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs on 2026-12-06.",
        "They exit 3 when the host cannot run Metal kernels through PyTorch.",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  metal-paged-contracts:\n" in workflow
    codes = (
        metal_paged_cli.EXIT_OK,
        metal_paged_cli.EXIT_REJECTED,
        metal_paged_cli.EXIT_INVALID,
        metal_paged_cli.EXIT_UNAVAILABLE,
    )
    assert codes == (0, 1, 2, 3)
    assert metal_paged_cli.CLAIMS == "cuda=false nvidia=false vllm=false serving=false"


def test_the_day_86_row_keeps_the_paged_attention_work_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 86 |")]
    _, code, lecture, manual = [cell.strip() for cell in row.strip("|").split("|")]

    for part in (
        "A paged and a contiguous float32 Metal decode attention kernel, checked "
        "against a float64 reference on ragged cases, present.",
        "One Apple GPU run that times each kernel beside "
        "torch.nn.functional.scaled_dot_product_attention and measures the KV "
        "memory of each side present.",
        "Sealed reports, independent verifiers, installed commands, and CI gates "
        "present.",
    ):
        assert part in code, part
    assert lecture.endswith(" pending user confirmation")
    assert "A read of the first logs of both CI jobs pending" in manual
    assert manual.endswith(" pending")
    text = flat(guide())
    assert "Ajay must still watch both talks." in text
    assert (
        "Ajay must still read the first log of the CI job `metal-paged-contracts`."
    ) in text
