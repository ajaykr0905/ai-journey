"""The radix cache half of the Day 89 README section and the progress row.

Each README command of the lab must be a guide command. Each README sentence
with a number must state the value of its guide sentence or guide table
row. The guide tests hold the guide to the code. The progress row must keep
the talks and the vLLM and SGLang benchmark pending.
"""

import re
import shlex
import tomllib
from pathlib import Path

from ai_journey import radix_cache_cli
from test_radix_cache_package import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
HEADING = (
    "\n## Model a radix prefix cache and measure prefix KV reuse on the local "
    "serving path\n"
)
PREVIOUS = (
    "\n## Measure speculative decoding on the local decode loop and model its gain\n"
)
GUIDE = "docs/radix-cache-scheduling-lab.md"
COMMAND = "ai-journey-radix-cache"
MODULE = ["PYTHONPATH=src", "python", "-m", radix_cache_cli.__name__]
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (
        "All 36 runs of the comparison read the same stand-ins as a run with no "
        "cache.",
        "All 36 runs read the same stand-ins as a run with no cache.",
    ),
    (
        "With the shared system prompt at 4096 cache tokens, the radix cache with "
        "the insert rule `prefill` saves 32900 prefill tokens.",
        "| shared-system-prompt | 4096 | radix-prefill | 0.838 | 32900 |",
    ),
    (
        "The block cache with blocks of 16 tokens saves 32336.",
        "| shared-system-prompt | 4096 | block-16 | 0.823 | 32336 |",
    ),
    (
        "In multi-turn chat at 4096 cache tokens with the rule `finish`, the "
        "cache-aware order raises the hit rate from 0.254 to 0.748.",
        "| multi-turn-chat | 4096 | radix-finish | fcfs | 0.254 |",
        "| multi-turn-chat | 4096 | radix-finish | lspf | 0.748 |",
    ),
    (
        "The longest wait grows from 346 to 575 steps.",
        "but the longest wait grows from 346 to 575 steps.",
    ),
    (
        "In the Theorem 3.1 batch, the cache-aware order computes 192 prefill "
        "tokens, the bound of the proof in Appendix A.3.",
        "The order `lspf` computes exactly 192 tokens, the bound of the proof in "
        "Appendix A.3.",
    ),
    ("Arrival order computes 408.", "Arrival order computes 408 tokens."),
    (
        "In the starvation case, the cold request waits 4 steps in arrival order.",
        "In arrival order, the cold request waits 4 steps for any n.",
    ),
    (
        "In the cache-aware order, it waits 4n steps for n hot requests: 8, 16, 32 "
        "and 64.",
        "In the cache-aware order, it waits 4n steps: 8, 16, 32 and 64.",
    ),
    (
        f"The report seal of the pinned config is `{PINNED_SHA256}`.",
        f"`{PINNED_SHA256}`",
    ),
)


def flat(text):
    return " ".join(text.split())


def section():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme.count(HEADING) == 1
    return readme.split(HEADING, 1)[1].split("\n## ", 1)[0]


def commands(text, start):
    """Each bash line of ``text`` that begins with ``start``, as shell words."""

    found = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            if words[: len(start)] == start:
                found.append(words[len(start) :])
    return found


def test_the_section_follows_the_day_88_section():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert readme.index(PREVIOUS) < readme.index(HEADING)
    assert readme.index(HEADING) < readme.index("\n## Project 1 release status\n")


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = commands(section(), [COMMAND])
    guide = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{radix_cache_cli.__name__}:main"
    assert [words[0] for words in readme] == [
        "simulate",
        "compare",
        "schedule",
        "verify",
    ]
    for words in readme:
        assert words in guide, words
        parsed = radix_cache_cli.build_parser().parse_args(words)
        if getattr(parsed, "config", None) is not None:
            assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    guide = flat((ROOT / GUIDE).read_text(encoding="utf-8"))

    for readme, *sources in FIGURES:
        assert readme in text, readme
        for source in sources:
            assert source in guide, source


def test_the_section_names_the_exit_codes_and_the_ci_job():
    text = flat(section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert (radix_cache_cli.EXIT_OK, radix_cache_cli.EXIT_REJECTED) == (0, 1)
    assert radix_cache_cli.EXIT_INVALID == 2
    assert (
        "The radix cache commands exit 0 on success and 1 when a run or a report "
        "fails its check." in text
    )
    assert "so they never exit 3." in text
    assert "CI job `radix-cache-contracts` runs the radix cache tests" in text
    assert workflow.count("\n  radix-cache-contracts:\n") == 1


def test_the_progress_row_keeps_the_talks_and_the_benchmark_pending():
    rows = [
        line
        for line in (ROOT / "PROGRESS.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("| 8")
    ]
    days = [row.split("|")[1].strip() for row in rows]
    (row,) = [row for row in rows if row.startswith("| 89 | ")]
    cells = [cell.strip() for cell in row.strip("|").split("|")]

    assert days[days.index("89") - 1] == "88"
    assert len(cells) == 4
    assert "radix tree prefix cache simulator" in cells[1]
    assert cells[1].endswith("No SGLang, vLLM, CUDA or NVIDIA GPU result present.")
    assert cells[2] == (
        "GPU MODE Lecture 35 and the Ray Summit vLLM talk pending user confirmation"
    )
    assert cells[3].startswith(
        "A benchmark of vLLM against SGLang on the same model and hardware pending."
    )
    for sentence in cells[3].split(". "):
        assert sentence.rstrip(".").endswith("pending"), sentence
