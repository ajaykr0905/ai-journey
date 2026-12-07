"""The theory half of the Day 88 README section and the progress row.

Each README command of the lab must be a guide command. Each README table of
the lab must be the guide table with the same header and the same paragraph
before it. Each README sentence with a number must state the value of its
guide sentence or of the pinned config. The guide tests hold the guide to
the code. The progress row must keep the comparisons with a real vLLM
server pending.
"""

import re
import shlex
import tomllib
from pathlib import Path

from ai_journey import spec_theory_cli
from ai_journey.spec_theory_config import load_config

ROOT = Path(__file__).resolve().parents[1]
HEADING = (
    "\n## Measure speculative decoding on the local decode loop and model its gain\n"
)
GUIDE = "docs/speculative-decoding-theory-lab.md"
PINNED = Path("config/day-88-spec-theory.json")
REPORT = Path("/tmp/day-88-spec-theory.json")
COMMAND = "ai-journey-spec-theory"
STARTS = [
    ["PYTHONPATH=src", "python", "-m", spec_theory_cli.__name__],
    [COMMAND],
]
BEST_K = [
    "alpha",
    "c = 0.05",
    "c = 0.10",
    "c = 0.20",
    "c = 0.30",
    "c = 0.40",
    "c = 0.50",
]
STOPS = [
    "GPU",
    "Context",
    "alpha",
    "Largest batch that pays",
    "First batch where it stops",
    "First compute-bound decode batch",
    "First batch that does not fit",
]
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (
        "The second part computes the formulas of Leviathan, Kalman and Matias 2023 "
        "in exact fractions.",
        "It computes the acceptance model of Leviathan, Kalman and Matias 2023 in "
        "exact fractions.",
    ),
    (
        "One speculative step gives `E(k, alpha) = (1 - alpha^(k + 1)) / (1 - "
        "alpha)` tokens, from Equation (1) of the paper.",
        "### Equation (1): the tokens of one step",
        "`E(k, alpha) = (1 - alpha^(k + 1)) / (1 - alpha)`",
    ),
    (
        "With a draft cost ratio `c`, the gain is `S(k, alpha, c) = E(k, alpha) / "
        "(k c + 1)`, from Theorem 3.8.",
        "### Theorem 3.8: the walltime gain",
        "`S(k, alpha, c) = E(k, alpha) / (k c + 1)`",
    ),
    ("Speculation pays in 53 of the 54 cells. The gain falls fast as `c` grows.",) * 2,
    (
        "All 12 numbers of Table 1 of the paper reproduce at their two printed "
        "decimals.",
        "Table 1 of the paper assumes `c = c_hat = 0`.",
        "All 12 numbers reproduce at their two printed decimals",
    ),
    (
        "The printed `alpha` and `c` give 9 of the 12 printed EXP values of Table "
        "4.",
        "The printed `alpha` and `c` give 9 of the 12 printed EXP values.",
    ),
    ("In the other 3 rows, the range of the rounding reaches the printed EXP.",) * 2,
    (
        "All 27 cells of the seeded draws pass at `k = 2`, 4 and 8.",
        "All 27 cells pass at `k = 2`, 4 and 8.",
    ),
    ("The config declares 8 sampling cases.", "The config declares 8 cases."),
    (
        "In each case, the output equals `p` exactly, and the acceptance equals "
        "`sum(min(p, q))`.",
    )
    * 2,
    (
        "The cost model uses the Day 61 lab plan of a 7B-class target decoder and "
        "the declared A100 and H100 inputs of Day 82.",
        "is the Day 61 plan of a 7B-class target decoder.",
        "holds the declared A100 and H100 inputs of Day 82.",
    ),
    ("On the A100 at 256 tokens, speculation pays up to batch 128.",) * 2,
    (
        "On the H100 at 256 tokens, it pays up to batch 512 at `alpha = 0.8`.",
        "speculation pays at larger batches on the H100: up to batch 512 at "
        "`alpha = 0.8`.",
    ),
    (
        "At 2048 tokens, speculation pays at every batch of the grid that fits, and "
        "the KV budget stops the batch at 256 first.",
        "In the grid, speculation pays at every batch that fits, and the KV budget "
        "stops the batch at 256 first.",
    ),
    (
        "Between the grid points 128 and 256, the room for one guess ends after "
        "batch 185.",
    )
    * 2,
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

    assert project["project"]["scripts"][COMMAND] == "ai_journey.spec_theory_cli:main"
    assert readme and all(argv in commands(guide(), STARTS) for argv in readme)
    parsed = [spec_theory_cli.build_parser().parse_args(argv) for argv in readme]
    tables_, prove, cost, verify = parsed
    assert [item.command for item in parsed] == ["tables", "prove", "cost", "verify"]
    assert tables_.config == prove.config == cost.config == verify.config == PINNED
    assert tables_.output is None and prove.output is None
    assert cost.output == verify.report == REPORT


def test_each_readme_table_is_the_guide_table_with_its_paragraph():
    readme = tables(readme_section())
    guided = tables(guide())

    for header in (BEST_K, STOPS):
        (mine,) = [rows for _, head, rows in readme if head == header]
        (stated,) = [rows for _, head, rows in guided if head == header]
        assert mine == stated, header
    (best,) = [before for before, head, _ in readme if head == BEST_K]
    (stops,) = [before for before, head, _ in readme if head == STOPS]
    (stated_best,) = [before for before, head, _ in guided if head == BEST_K]
    (stated_stops,) = [before for before, head, _ in guided if head == STOPS]
    # The README paragraph ends with the guide paragraph of the same table.
    assert best.endswith(stated_best)
    assert stops.endswith(stated_stops)


def test_each_readme_figure_is_the_value_its_guide_or_config_states():
    section = flat(readme_section())
    text = flat(guide())
    config = load_config(ROOT / PINNED)

    for mine, *stated in FIGURES:
        assert mine in section, mine
        for words in stated:
            assert words in text, words
    cells_of_the_grid = len(config.acceptance.alphas) * len(
        config.acceptance.draft_costs
    )
    assert cells_of_the_grid == 54
    assert len(config.cases) == 8
    assert len(config.acceptance.alphas) * len(config.simulation.draft_tokens) == 27
    assert config.simulation.draft_tokens == (2, 4, 8)
    assert [table.key for table in config.tables] == ["table_1", "table_4"]


def test_readme_states_the_ci_job_and_boundary_of_the_theory_lab():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "The cost tables are a model. They are not a measurement.",
        "The theory lab timed nothing.",
        "Its cost tables come from declared A100 and H100 inputs and the stated "
        "formulas.",
        "No target model, draft model or GPU ran for them.",
        "CI job `spec-theory-contracts` runs the theory tests with NumPy and "
        "without torch.",
        "It runs the installed `tables`, `prove` and `cost` commands, and it "
        "requires the seal of the report of the pinned config.",
        "Then the installed `verify` must accept that report.",
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs with the Day "
        "88 files on 2026-12-06.",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  spec-theory-contracts:\n" in workflow
    for phrase in (
        "The cost tables are a model. They are not a measurement.",
        "The lab timed nothing.",
        "The cost tables come from declared A100 and H100 inputs and the stated "
        "formulas.",
    ):
        assert phrase in flat(guide()), phrase
    codes = (
        spec_theory_cli.EXIT_OK,
        spec_theory_cli.EXIT_REJECTED,
        spec_theory_cli.EXIT_INVALID,
    )
    assert codes == (0, 1, 2)
    assert not hasattr(spec_theory_cli, "EXIT_UNAVAILABLE")
    for phrase in (
        "The theory commands exit 0 on success.",
        "They exit 1 when a pattern, a paper row, a draw, a proof or a report fails.",
        "No theory command needs vLLM, a GPU or a network, so they never exit 3.",
    ):
        assert phrase in section, phrase
    for claim in ("measured=false", "vllm=false", "gpu=false", "timed=false"):
        assert claim in spec_theory_cli.BOUNDARY_LINE.split(), claim


def test_the_day_88_row_keeps_the_theory_comparisons_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 88 |")]
    _, code, _, manual = [cell.strip() for cell in row.strip("|").split("|")]

    for part in (
        "The formulas of Leviathan, Kalman and Matias 2023 in exact fractions "
        "present.",
        "A proof of speculative sampling by enumeration and a declared A100 and "
        "H100 cost model present.",
    ):
        assert part in code, part
    for part in (
        "Own comparison of the acceptance rate of a real vLLM server with the lab "
        "tables pending.",
        "Own comparison of a measured gain with the cost model pending.",
    ):
        assert part in manual, part
    text = flat(guide())
    assert (
        "Ajay must still read the acceptance rate that a real vLLM server reports "
        "and compare it with the tables of this lab."
    ) in text
    assert (
        "Ajay must still compare a measured gain with the cost model at the same "
        "batch size and context."
    ) in text
