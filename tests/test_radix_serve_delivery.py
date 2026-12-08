"""The measured half of the Day 89 README section.

Each README command of the lab must be a guide command. Each README sentence
with a number must state the value of its guide sentence or guide table
row. A CPU time must come from the CPU table, and an MPS time from the MPS
table. The guide tests hold the guide to the code and to the pinned report.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import radix_serve_cli
from test_radix_cache_delivery import commands, flat, section

ROOT = Path(__file__).resolve().parents[1]
GUIDE = "docs/radix-serve-lab.md"
COMMAND = "ai-journey-radix-serve"
MODULE = ["python", "-m", radix_serve_cli.__name__]
SEAL = "8c789203a09ae01f58adf8cd078f8526975687b9597b7020f71a26e49752a69a"
CPU = "CPU, one thread."
MPS = "MPS on the Apple GPU."
# Each README sentence, then the part of the guide and the text there that
# states the same value.
FIGURES = (
    (
        "The run serves four seeded workloads in three modes: no reuse, reuse in "
        "arrival order and reuse in longest-prefix-first order.",
        ("all", "It serves four seeded workloads in three modes"),
    ),
    (
        "The pinned run started on 2026-12-06 at 11:01:57 IST under the shared "
        "timing lock.",
        ("all", "The pinned run started on 2026-12-06 at 11:01:57 IST, under the"),
    ),
    (
        "The `uptime` command printed load averages of 4.28, 5.01 and 4.35 before "
        "the run, and 5.66, 5.12 and 4.48 after it. Other jobs made the load before "
        "the run.",
        (
            "all",
            "The `uptime` command printed load averages of 4.28, 5.01 and 4.35 "
            "before the run, and 5.66, 5.12 and 4.48 after it. Other jobs made the "
            "load before the run.",
        ),
    ),
    (
        "It compared the tokens of 576 passes and 13,824 sequences with the "
        "reference, with no mismatch.",
        (
            "all",
            "It compared the tokens of 576 passes and 13,824 sequences with the "
            "reference, with no mismatch.",
        ),
    ),
    (
        f"Its report seal is `{SEAL}`.",
        ("all", f"Its report seal (`report_sha256`) is `{SEAL}`."),
    ),
    (
        "In `shared-system-prompt` at batch size 1, both orders hit 3,680 tokens.",
        ("all", "| `shared-system-prompt` | 1 | 3,680 | 3,680 |"),
    ),
    (
        "In `multi-turn-chat` at batch size 1, longest-prefix-first hits 1,304 "
        "tokens, and arrival order hits 716.",
        (
            "all",
            "at batch size 1, longest-prefix-first gives 1,304 hit tokens, and "
            "arrival order gives 716.",
        ),
    ),
    (
        "On the CPU with one thread, the median TTFT of `shared-system-prompt` at "
        "batch size 1 was 7.852 ms with no reuse.",
        ("cpu", "| `shared-system-prompt-no-reuse-batch-1` | 7.852 |"),
    ),
    (
        "With reuse in arrival order, it was 2.227 ms at the same batch size.",
        ("cpu", "| `shared-system-prompt-reuse-fcfs-batch-1` | 2.227 |"),
    ),
    (
        "The load averages were 4.56, 4.99 and 4.37 before the first timed pass, "
        "and 5.66, 5.12 and 4.48 after the last timed pass.",
        (
            "all",
            f"{CPU} Load averages 4.56, 4.99 and 4.37 before the first timed pass, "
            "and 5.66, 5.12 and 4.48 after the last timed pass.",
        ),
    ),
    (
        "On MPS, the same median TTFT was 7.152 ms with no reuse and 5.926 ms with "
        "reuse in arrival order.",
        ("mps", "| `shared-system-prompt-no-reuse-batch-1` | 7.152 |"),
        ("mps", "| `shared-system-prompt-reuse-fcfs-batch-1` | 5.926 |"),
    ),
    (
        "The load averages were 4.44, 4.96 and 4.36 before the first timed pass, "
        "and 5.66, 5.12 and 4.48 after the last timed pass.",
        (
            "all",
            f"{MPS} Load averages 4.44, 4.96 and 4.36 before the first timed pass, "
            "and 5.66, 5.12 and 4.48 after the last timed pass.",
        ),
    ),
)


def parts():
    guide = flat((ROOT / GUIDE).read_text(encoding="utf-8"))
    assert guide.count(CPU) == 1 and guide.count(MPS) == 1
    cpu = guide.split(CPU, 1)[1].split(MPS, 1)[0]
    mps = guide.split(MPS, 1)[1].split(" ### ", 1)[0]
    return {"all": guide, "cpu": cpu, "mps": mps}


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = commands(section(), [COMMAND])
    guide = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == f"{radix_serve_cli.__name__}:main"
    assert [words[0] for words in readme] == ["run", "verify"]
    assert readme == guide
    for words in readme:
        parsed = radix_serve_cli.build_parser().parse_args(words)
        assert (ROOT / parsed.config).is_file()
        for name in ("output", "report"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_the_value_of_its_guide_table():
    text = flat(section())
    found = parts()

    for readme, *sources in FIGURES:
        assert readme in text, readme
        for part, source in sources:
            assert source in found[part], (part, source)


def test_the_section_names_the_exit_codes_the_boundary_and_the_ci_job():
    text = flat(section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert radix_serve_cli.EXIT_UNAVAILABLE == 3
    assert radix_serve_cli.EXIT_INTERRUPTED == 130
    assert "They exit 130 after a SIGINT." in text
    assert (
        "Evidence boundary: no SGLang or vLLM server, CUDA or NVIDIA GPU ran for "
        "either lab." in text
    )
    assert "CI job `radix-serve-contracts` runs the radix-serve tests" in text
    assert (
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs with the Day "
        "89 files on 2026-12-06." in text
    )
    assert workflow.count("\n  radix-serve-contracts:\n") == 1
    for link in re.findall(r"\]\((docs/[^)]+)\)", section()):
        assert (ROOT / link).is_file(), link
    assert {"docs/radix-cache-scheduling-lab.md", GUIDE} <= set(
        re.findall(r"\]\((docs/[^)]+)\)", section())
    )
