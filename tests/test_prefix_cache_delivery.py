"""The prefix cache half of the Day 87 README section and the progress row.

Each README command must be a guide command, and each README table row must
be a row of the guide table with the same header. The verdict counts of the
README must be the counts of the two model tables of the guide. The guide
tests hold those tables to the code. The progress row must keep the talks and
the learner's own vLLM work pending.
"""

import re
import shlex
import tomllib
from collections import Counter
from pathlib import Path

from ai_journey import prefix_cache_cli
from ai_journey.prefix_cache_lifecycle import DESIGN_BLOCK_SIZE, DESIGN_BLOCKS

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Simulate prefix caching and load-test the local decode loop\n"
GUIDE = "docs/prefix-cache-disaggregation-lab.md"
PINNED = Path("config/day-87-prefix-cache.json")
REPORT = Path("/tmp/day-87-prefix-cache.json")
COMMAND = "ai-journey-prefix-cache"
STARTS = [
    ["PYTHONPATH=src", "python", "-m", prefix_cache_cli.__name__],
    ["python", "-m", prefix_cache_cli.__name__],
    [COMMAND],
]
HITS = [
    "Workload",
    "Block size",
    "Cache tokens",
    "Hit rate",
    "Saved prefill tokens",
    "Peak used blocks",
    "Peak used tokens",
    "Peak logical blocks",
    "Evictions",
    "Admission waits",
]
MODEL = [
    "Prompt",
    "Output",
    "Prefill ms",
    "Decode step ms",
    "Colocated step ms",
    "Interference removed ms",
    "NVLink KV move ms",
    "NVLink",
    "InfiniBand KV move ms",
    "InfiniBand share",
    "InfiniBand",
    "Prefill GPUs",
]
A100 = "NVIDIA A100 80GB SXM, with NVLink 3 in the node and HDR InfiniBand between"
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (
        "At 4096 tokens, the cache evicts that history, and the hit rate falls to "
        "0.261.",
    )
    * 2,
    (
        "Every run reads the same KV stand-ins as a run with no cache.",
        "Every run reads the same KV stand-ins as a run with no cache.",
    ),
    (
        "The disaggregation model compares two layouts of one decode GPU that "
        "serves 16 streams.",
        "The model compares two layouts of one decode GPU that serves `D = 16` "
        "streams.",
    ),
    (
        "The disaggregated layout also uses more GPUs: up to 25 prefill GPUs for "
        "each A100 decode GPU.",
        "The last column gives the prefill GPUs that one decode GPU needs in steady "
        "state, up to 25 on the A100.",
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
    """Each table of ``text``: the paragraph before it, its header and its rows."""

    found = []
    previous = ""
    for block in re.split(r"\n\s*\n", text):
        lines = block.strip().splitlines()
        if len(lines) > 2 and all(line.startswith("|") for line in lines):
            found.append(
                (flat(previous), cells(lines[0]), [cells(line) for line in lines[2:]])
            )
        previous = block
    return found


def test_each_readme_command_is_a_guide_command_and_chains():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = commands(readme_section(), [[COMMAND]])

    assert project["project"]["scripts"][COMMAND] == "ai_journey.prefix_cache_cli:main"
    assert readme and all(argv in commands(guide(), STARTS) for argv in readme)
    parsed = [prefix_cache_cli.build_parser().parse_args(argv) for argv in readme]
    assert [arguments.command for arguments in parsed] == [
        "simulate",
        "workload",
        "disaggregate",
        "verify",
    ]
    _, workload, model, verify = parsed
    assert workload.config == model.config == verify.config == PINNED
    assert model.output == verify.report == REPORT


def test_each_readme_table_row_is_a_row_of_the_guide_table():
    readme = tables(readme_section())
    guided = tables(guide())

    (hits,) = [rows for _, head, rows in readme if head == HITS]
    (guide_hits,) = [rows for _, head, rows in guided if head == HITS]
    assert hits and all(row in guide_hits for row in hits)
    assert {row[1] for row in hits} == {"16"}
    (model,) = [rows for _, head, rows in readme if head == MODEL]
    (a100,) = [
        rows for before, head, rows in guided if head == MODEL and A100 in before
    ]
    assert model and all(row in a100 for row in model)
    assert "This part of the A100 table uses NVLink 3 in the node and HDR " in (
        flat(readme_section())
    )


def test_the_readme_verdict_counts_are_the_counts_of_both_model_tables():
    models = [rows for _, head, rows in tables(guide()) if head == MODEL]
    rows = [row for table in models for row in table]
    nvlink = Counter(row[MODEL.index("NVLink")] for row in rows)
    infiniband = Counter(row[MODEL.index("InfiniBand")] for row in rows)
    section = flat(readme_section())

    assert len(models) == 2 and len(rows) == 18
    assert nvlink == {"disaggregate": 9, "colocate": 9}
    assert infiniband == {"disaggregate": 7, "link-bound": 2, "colocate": 9}
    assert (
        "Over the 18 cells of both GPUs, NVLink gives 9 `disaggregate` and 9 "
        "`colocate` verdicts. InfiniBand gives 7 `disaggregate`, 2 `link-bound` "
        "and 9 `colocate` verdicts."
    ) in section


def test_each_readme_figure_is_the_value_its_guide_states():
    section = flat(readme_section())
    text = flat(guide())

    for mine, *stated in FIGURES:
        assert mine in section, mine
        for words in stated:
            assert words in text, words
    assert (DESIGN_BLOCK_SIZE, DESIGN_BLOCKS) == (4, 10)
    assert len(prefix_cache_cli.PAGE_FACTS) == 5
    assert (
        "The replay of the design page example uses blocks of 4 tokens and 10 "
        "blocks. It matches the 5 facts that the page states."
    ) in section


def test_readme_states_the_ci_job_and_boundary_of_the_prefix_cache_lab():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "Evidence boundary: the prefix cache lab times nothing.",
        "Its tokens are synthetic, and its KV content is a SHA-256 stand-in, not "
        "tensors.",
        "The disaggregation tables are a model of declared inputs.",
        "No GPU, NVLink link or InfiniBand link ran.",
        "CI job `prefix-cache-cpu` runs the Day 87 prefix cache tests with the "
        "tests of the earlier prefix lab, on Linux with CPU-only torch.",
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs with the Day "
        "87 files on 2026-12-06.",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  prefix-cache-cpu:\n" in workflow
    codes = (
        prefix_cache_cli.EXIT_OK,
        prefix_cache_cli.EXIT_REJECTED,
        prefix_cache_cli.EXIT_INVALID,
    )
    assert codes == (0, 1, 2)
    assert (
        "No prefix cache command needs vLLM, a GPU or a network, so they never "
        "exit 3."
    ) in section
    for flag in ("vllm=false", "gpu=false", "timed=false"):
        assert flag in prefix_cache_cli.MODEL_BOUNDARY.split(), flag
        assert flag in prefix_cache_cli.CACHE_BOUNDARY.split(), flag


def test_the_day_87_row_keeps_the_prefix_cache_work_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 87 |")]
    _, code, lecture, manual = [cell.strip() for cell in row.strip("|").split("|")]

    for part in (
        "A prefix cache simulator with chained block keys and LRU eviction that "
        "replays the example of the vLLM design page present.",
        "A declared disaggregated prefill and decode model on A100, H100, NVLink "
        "and InfiniBand inputs present.",
        "No vLLM server, CUDA, NVIDIA GPU or cloud instance result present.",
    ):
        assert part in code, part
    assert lecture == "Both vLLM Office Hours sessions pending user confirmation"
    assert (
        "Own comparison of a real prefix cache hit rate with the simulator pending."
        in (manual)
    )
    assert manual.endswith(" pending")
    text = flat(guide())
    assert "Ajay must still watch both talks." in text
    assert "Ajay must still start a real vLLM server and load-test it." in text
