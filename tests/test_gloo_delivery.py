"""The gloo half of the Day 83 README section and the progress row.

Each README command must be a guide command, and each README cell must be the
value that the guide quotes from the pinned run. The guide tests hold those
cells to the rules of the sweep. The progress row must keep the lectures and
the learner's own work pending.
"""

import re
import shlex
import tomllib
from pathlib import Path

from ai_journey import gloo_cli
from ai_journey.gloo_config import load_config
from ai_journey.gloo_report import MEASUREMENT_BOUNDARY

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Simulate ring and tree all-reduce and time gloo on one CPU\n"
GUIDE = "docs/gloo-allreduce-lab.md"
PINNED = Path("config/day-83-gloo-allreduce.json")
REPORT = Path("/tmp/day-83-gloo-allreduce.json")
COMMAND = "ai-journey-gloo"
STARTS = [["python", "-m", gloo_cli.__name__], [COMMAND]]
TIMES = (
    "| Size | 2 ranks, median (IQR) | 2 ranks, busbw | 4 ranks, median (IQR) "
    "| 4 ranks, busbw | 8 ranks, median (IQR) | 8 ranks, busbw |"
)
# Each README sentence, with the guide sentence that states the same value.
FIGURES = (
    (
        "The pinned run started at 10:28:39 IST on 2026-11-27, under the timing "
        "lock of the shared host.",
        "The pinned run started at 10:28:39 IST on 2026-11-27, from a clean tree. "
        "It ran under the timing lock of the shared host.",
    ),
    (
        "The `uptime` command printed load averages of 6.68, 6.37 and 5.94 before "
        "the run, and 8.32, 6.74 and 6.08 after it. Other jobs on the host caused "
        "this load.",
    )
    * 2,
    (
        "At 64 MiB, busbw fell from 2.779 GB/s at 2 ranks to 0.902 GB/s at 8 ranks. "
        "On equal links, the bus factor would keep busbw level.",
    )
    * 2,
    (
        "gives a = 292.5 us and 1/b = 3.593 GB/s at 2 ranks.",
        "| 2 | 292.5 | 0.2783 | 3.593 | 1.00 MiB | 0.340 |",
    ),
    (
        "The 2-rank world fails too, because its own line misses by 34%.",
        "The reference world fails too, because its own line misses by 34%.",
    ),
    (
        "predicts no world within the declared tolerance of 0.25.",
        "The config declares the 2-rank world as the reference and a tolerance "
        "of 0.25.",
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
            found += [
                words[len(start) :] for start in STARTS if words[: len(start)] == start
            ]
    return found


def rows(text, header):
    lines = text.splitlines()
    found = []
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("|"):
            break
        found.append([cell.strip() for cell in line.strip("|").split("|")])
    return found


def guide_tables():
    """Map each world size of the pinned run to the rows of its guide table."""

    pattern = r"(\d) ranks\. Load averages .*?\n\n(\|.*?)\n\n"
    tables = {}
    for ranks, table in re.findall(pattern, guide(), flags=re.DOTALL):
        tables[int(ranks)] = [
            [cell.strip() for cell in line.strip("|").split("|")]
            for line in table.splitlines()[2:]
        ]
    return tables


def test_each_readme_command_is_a_guide_command_and_chains():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = commands(readme_section())

    assert project["project"]["scripts"][COMMAND] == "ai_journey.gloo_cli:main"
    assert readme and all(argv in commands(guide()) for argv in readme)
    run, verify = (gloo_cli.build_parser().parse_args(argv) for argv in readme)
    assert (run.command, verify.command) == ("run", "verify")
    assert run.config == verify.config == PINNED
    assert verify.report == run.output == REPORT


def test_the_readme_timing_table_holds_the_cells_of_the_pinned_run():
    readme = rows(readme_section(), TIMES)
    tables = guide_tables()
    config = load_config(ROOT / PINNED)

    assert sorted(tables) == list(config.launch.world_sizes) == [2, 4, 8]
    assert [row[0] for row in readme] == [row[0] for row in tables[2]]
    assert len(readme) == len(config.benchmark.sizes())
    for index, row in enumerate(readme):
        cells = []
        for ranks in (2, 4, 8):
            size, median, iqr, _, busbw, _ = tables[ranks][index]
            assert size == row[0]
            cells += [f"{median} ({iqr})", busbw]
        assert row[1:] == cells, row[0]
    assert "Each cell gives the median time of one all-reduce in microseconds" in (
        flat(readme_section())
    )


def test_each_readme_figure_is_the_value_its_guide_states():
    section = flat(readme_section())
    text = flat(guide())

    for mine, stated in FIGURES:
        assert mine in section, mine
        assert stated in text, stated


def test_readme_states_the_ci_job_and_boundary_of_the_gloo_lab():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "The gloo numbers come from local CPU processes on one shared host, over "
        "the loopback interface, at the stated load averages.",
        "They are host-specific CPU measurements, not portable figures.",
        "The labs used no NCCL, no GPU, no NVLink, no NVSwitch and no InfiniBand, "
        "and they ran on one host only.",
        "CI job `gloo-allreduce-contracts` runs the gloo tests on Linux with "
        "CPU-only torch.",
        "It runs one tiny 2-rank gloo sweep for correctness only, and it verifies "
        "the recorded report.",
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs on 2026-12-06.",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  gloo-allreduce-contracts:\n" in workflow
    codes = (
        gloo_cli.EXIT_OK,
        gloo_cli.EXIT_REJECTED,
        gloo_cli.EXIT_INVALID,
        gloo_cli.EXIT_UNAVAILABLE,
        gloo_cli.EXIT_INTERRUPTED,
    )
    assert codes == (0, 1, 2, 3, 130)
    assert "and 130 after a SIGINT." in section
    for flag in ("nccl_used", "gpu_used"):
        assert MEASUREMENT_BOUNDARY[flag] is False, flag


def test_the_day_83_row_keeps_the_gloo_work_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 83 |")]
    _, code, lecture, manual = [cell.strip() for cell in row.strip("|").split("|")]

    for part in (
        "A gloo all-reduce sweep between local CPU processes over the loopback "
        "interface present.",
        "One pinned run of 2, 4 and 8 ranks, with an alpha-beta fit and a ring "
        "formula comparison, present.",
        "No NCCL, GPU, NVLink, NVSwitch or InfiniBand measurement present.",
    ):
        assert part in code, part
    assert "GPU MODE Lecture 17 and the NCCL talk pending user confirmation" in (
        lecture
    )
    assert "Own comparison of its busbw with the model and the link peaks" in manual
    assert "A read of the first logs of both CI jobs pending" in manual
    assert manual.endswith(" pending")
