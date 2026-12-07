"""The paged KV half of the Day 86 README section and the progress row.

Each README command must be a guide command, and each README table row must
be a row of the guide table with the same header. The guide tests hold those
rows to the code. The README derivation must be the derivation of the pinned
config. The progress row must keep the talks and the learner's own vLLM work
pending.
"""

import re
import shlex
import tomllib
from pathlib import Path

from ai_journey import paged_kv_cli
from ai_journey.paged_kv_config import load_config
from ai_journey.paged_kv_waste import derivation

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Page the KV cache and time paged attention on the Apple GPU\n"
GUIDE = "docs/paged-kv-cache-lab.md"
PINNED = Path("config/day-86-paged-kv.json")
REPORT = Path("/tmp/day-86-paged-kv.json")
COMMAND = "ai-journey-paged-kv"
STARTS = [
    ["PYTHONPATH=src", "python", "-m", paged_kv_cli.__name__],
    ["python", "-m", paged_kv_cli.__name__],
    [COMMAND],
]
WASTE = [
    "Length set",
    "Scheme",
    "Batch",
    "Used",
    "Reserved",
    "Internal",
    "External",
    "Free",
]
RUNS = [
    "Length set",
    "Requests",
    "Mode",
    "Steps",
    "Preemptions",
    "Blocks moved to the CPU",
    "Tokens recomputed",
    "Peak CPU blocks",
    "Filled share of allocated slots",
]
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (
        "Contiguous chunks fit 7 requests in every set, because the budget holds "
        "7 chunks of 2048 slots.",
    )
    * 2,
    (
        "With blocks of 16, the same budget fits 30 ShareGPT or 196 Alpaca mean "
        "requests.",
    )
    * 2,
    (
        "Only the batch of 7 matches a value of the paper by the same arithmetic: "
        "Orca (Max) 7.00 in Figure 13.",
        "| Batch, chunks of 2048 | 7 | Orca (Max): 7.00, Figure 13, both traces |",
        "Only the Orca (Max) batch matches the arithmetic of the model",
    ),
    (
        "The FCFS runs use 983 GPU blocks and 983 CPU blocks of 16 slots.",
        "983 GPU blocks. The CPU pool also holds 983 blocks.",
    ),
    (
        "A read through the block tables gives the exact tokens of all 1,216 "
        "sequences of the four runs.",
        "A read through the tables gives the exact tokens of all 1,216 sequences "
        "of the four runs.",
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

    assert project["project"]["scripts"][COMMAND] == "ai_journey.paged_kv_cli:main"
    assert readme and all(argv in commands(guide(), STARTS) for argv in readme)
    parsed = [paged_kv_cli.build_parser().parse_args(argv) for argv in readme]
    assert [arguments.command for arguments in parsed] == [
        "simulate",
        "simulate",
        "waste",
        "verify",
    ]
    example, simulated, waste, verify = parsed
    assert example.example == "figure-6"
    assert simulated.config == waste.config == verify.config == PINNED
    assert waste.output == verify.report == REPORT


def test_each_readme_table_row_is_a_row_of_the_guide_table():
    readme = tables(readme_section())
    guided = tables(guide())

    for header in (WASTE, RUNS):
        (rows,) = [rows for head, rows in readme if head == header]
        candidates = [found for head, found in guided if head == header]
        assert rows and candidates, header
        assert any(all(row in found for row in rows) for found in candidates), header
    (runs,) = [rows for head, rows in readme if head == RUNS]
    assert runs == [rows for head, rows in guided if head == RUNS][0]


def test_the_readme_derivation_is_the_derivation_of_the_pinned_config():
    config = load_config(ROOT / PINNED)
    steps = derivation(config)
    token = steps["kv_bytes_per_token"]
    section = flat(readme_section())

    assert (
        token["keys_and_values"],
        token["layers"],
        token["attention_heads"],
        token["head_dim"],
        token["bytes_per_element"],
        token["bytes"],
    ) == (2, 40, 40, 128, 2, 819200)
    assert (steps["budget"]["kv_cache_gib"], steps["budget"]["slots"]) == (12, 15728)
    assert config.kv_budget_bytes // (16 * config.kv_bytes_per_token) == 983
    assert (
        "One OPT-13B token takes 2 x 40 layers x 40 heads x 128 x 2 bytes = "
        "819,200 bytes of KV cache."
    ) in section
    assert "The declared KV budget of 12 GiB holds 15,728 token slots." in section


def test_each_readme_figure_is_the_value_its_guide_states():
    section = flat(readme_section())
    text = flat(guide())

    for mine, *stated in FIGURES:
        assert mine in section, mine
        for words in stated:
            assert words in text, words


def test_readme_states_the_ci_job_and_boundary_of_the_paged_kv_lab():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "Evidence boundary: the paged KV lab times nothing, and its tables are a "
        "model.",
        "The config declares each value of the paper as an input, with its source.",
        "The block manager stores token ids, not key and value vectors.",
        "The labs used no vLLM, no CUDA and no NVIDIA GPU.",
        "CI job `paged-kv-contracts` runs the paged KV tests with NumPy and without "
        "torch, and it fails on a skipped test.",
        "It replays Figure 8, runs one length set, builds the report of the pinned "
        "config, requires its digest and verifies it.",
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs on 2026-12-06.",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  paged-kv-contracts:\n" in workflow
    codes = (
        paged_kv_cli.EXIT_OK,
        paged_kv_cli.EXIT_REJECTED,
        paged_kv_cli.EXIT_INVALID,
    )
    assert codes == (0, 1, 2)
    assert (
        "No paged KV command needs vLLM, a GPU or a network, so they never exit 3."
    ) in section
    for flag in ("vllm=false", "gpu=false", "cuda=false", "timed=false"):
        assert flag in paged_kv_cli.BOUNDARY_LINE.split(), flag


def test_the_day_86_row_keeps_the_paged_kv_work_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 86 |")]
    _, code, lecture, manual = [cell.strip() for cell in row.strip("|").split("|")]

    for part in (
        "An exact paged KV block manager that replays figures 6 to 9 of the "
        "PagedAttention paper present.",
        "FCFS runs with swap and recompute preemption on a declared OPT-13B pool "
        "present.",
        "A declared KV waste model of contiguous chunks and blocks present.",
        "No vLLM, CUDA or NVIDIA GPU result present.",
    ):
        assert part in code, part
    assert lecture == (
        "The SOSP 2023 PagedAttention talk and the PyTorch vLLM talk pending user "
        "confirmation"
    )
    assert "Own reading of the PagedAttention paper alongside the talk pending." in (
        manual
    )
    assert "A vLLM install that serves a 1B model locally pending." in manual
    assert manual.endswith(" pending")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    assert updated >= "2026-12-04"
    assert "Ajay must still install vLLM and serve a 1B model locally." in flat(guide())
