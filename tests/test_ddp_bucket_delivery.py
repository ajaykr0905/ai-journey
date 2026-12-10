"""The bucketing half of the Day 84 README section and the progress row.

Each README command must be a guide command, and each README cell must be
the value that the guide states for the pinned run. The guide tests hold
those cells to the simulator and to each other. The progress row must keep
the talks, the GPU run and the first CI logs pending.
"""

import re
import shlex
import tomllib
from pathlib import Path

from ai_journey import ddp_bucket_cli
from ai_journey.ddp_bucket_config import load_config
from ai_journey.ddp_bucket_report import MEASUREMENT_BOUNDARY
from test_ddp_bucket_ci_contract import TIMEOUT_MINUTES

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Check DDP gradient buckets and model ZeRO memory on one CPU\n"
GUIDE = "docs/ddp-gradient-bucketing-lab.md"
PINNED = Path("config/day-84-ddp-bucketing.json")
REPORT = Path("/tmp/day-84-ddp-bucketing.json")
COMMAND = "ai-journey-ddp-bucket"
STARTS = [["python", "-m", ddp_bucket_cli.__name__], [COMMAND]]
SCALING = "| Cap (MiB) | Buckets | T1 (IQR) | T2 (IQR) | T4 (IQR) | E2 | E4 |"
# Each README sentence, with the guide sentence that states the same value.
FIGURES = (
    ("All 30 cases matched the simulator exactly.",) * 2,
    (
        "The simulator predicts from the recorded parameter list and ready "
        "order, and it never sees the buckets first.",
        "The simulator predicts from the recorded parameter list and ready "
        "order, and it never sees the buckets first.",
    ),
    (
        "For the GPT-2 model, autograd makes each LayerNorm weight ready before "
        "its bias, so the ready order is not the reverse of registration.",
        "For `gpt2`, autograd makes each LayerNorm weight ready before its bias, "
        "so the ready order is not the reverse of registration.",
    ),
    (
        "For the GPT-2 model of the sweep, the default gives a first bucket of "
        "2363904 bytes. A 2.25 MiB weight closed that 1 MiB bucket. An explicit "
        "cap of 25 MiB gives a first bucket of 26617344 bytes.",
    )
    * 2,
    (
        "The sweep model is a GPT-2 with 7209216 parameters, so each step "
        "all-reduces 28836864 bytes of float32 gradients.",
        "It has 7209216 parameters, so each step all-reduces 28836864 bytes",
    ),
    (
        "The pinned run used the pinned config on 2026-11-28 from 13:45 to 13:48 "
        "IST, under the shared timing lock.",
        "The pinned run used the pinned config on 2026-11-28 from 13:45 to 13:48 "
        "IST, under the shared timing lock.",
    ),
    (
        "The `uptime` command printed load averages of 9.78, 10.28 and 10.81 "
        "before the run and 8.92, 9.87 and 10.53 after it.",
    )
    * 2,
    (
        "Around the 9 starts of the ranks, the 1-minute load average stayed "
        "between 8.92 and 10.90.",
        "The sweep started its ranks 9 times, once for each world size in each "
        "round. Around these starts, the 1-minute load average stayed between "
        "8.92 and 10.90.",
    ),
    (
        "The report digest is `55202a51`.",
        "`55202a51aa107077b837667be417ca80810259d9d9b3b3102e6fcc54e131d5f3`",
    ),
    (
        "With a 1 MiB cap, T2 is 76.45 ms against a T1 of 79.43 ms, so the "
        "speedup is 1.04.",
    )
    * 2,
    ("With a 25 MiB or a 100 MiB cap, two ranks were slower than one rank.",) * 2,
    (
        "With a 1 MiB cap on 4 ranks, the efficiency is 0.212, and 1 / 0.212 is "
        "4.72. That is 2.84 for compute and 1.88 for communication.",
    )
    * 2,
    (
        "On 4 ranks with a 1 MiB cap, 37.39 ms of communication stayed exposed. "
        "The 13 bucket all-reduces alone took 42.34 ms.",
    )
    * 2,
    ("A loaded host makes these scaling numbers worse and noisier.",) * 2,
    (
        "The largest parameter difference was 2.38e-07 on 1 rank, 1.79e-07 on 2 "
        "ranks and 2.38e-07 on 4 ranks. The declared bound is 1e-05.",
        "copy was 2.38e-07 on 1 rank, 1.79e-07 on 2 ranks and 2.38e-07 on 4 "
        "ranks. The declared bound is 1e-05,",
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


def tables(text, header):
    """The rows of each Markdown table in ``text`` whose header is ``header``."""

    lines = text.splitlines()
    found = []
    for index, line in enumerate(lines):
        if line != header:
            continue
        rows = []
        for row in lines[index + 2 :]:
            if not row.startswith("|"):
                break
            rows.append([cell.strip() for cell in row.strip("|").split("|")])
        found.append(rows)
    return found


def test_each_readme_command_is_a_guide_command_and_chains():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = commands(readme_section())

    assert project["project"]["scripts"][COMMAND] == "ai_journey.ddp_bucket_cli:main"
    assert readme and all(argv in commands(guide()) for argv in readme)
    simulate, run, verify = (
        ddp_bucket_cli.build_parser().parse_args(argv) for argv in readme
    )
    assert (simulate.command, run.command, verify.command) == (
        "simulate",
        "run",
        "verify",
    )
    assert simulate.config == run.config == verify.config == PINNED
    assert verify.report == run.output == REPORT


def test_the_readme_scaling_tables_are_the_guide_tables():
    text = guide()
    strong, weak = tables(readme_section(), SCALING)
    config = load_config(ROOT / PINNED)

    assert strong == tables(text.split("### Strong scaling", 1)[1], SCALING)[0]
    assert weak == tables(text.split("### Weak scaling", 1)[1], SCALING)[0]
    caps = [str(cap) for cap in config.scaling.bucket_caps_mb]
    assert [row[0] for row in strong] == [row[0] for row in weak] == caps
    assert config.scaling.world_sizes == (1, 2, 4)
    assert (config.scaling.strong_global_batch, config.scaling.weak_per_rank_batch) == (
        16,
        4,
    )
    section = flat(readme_section())
    assert "Strong scaling keeps a global batch of 16 rows" in section
    assert "Weak scaling keeps 4 rows on each rank" in section
    assert "over the 36 steps of a point" in section
    assert "A point pools the 36 steps of its 3 rounds." in flat(text)


def test_each_readme_figure_is_the_value_its_guide_states():
    section = flat(readme_section())
    text = flat(guide())

    for mine, stated in FIGURES:
        assert mine in section, mine
        assert stated in text, stated


def test_readme_states_the_ci_job_and_the_boundary_of_the_bucketing_lab():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "the bucketing times come from local CPU processes with gloo on one "
        "shared host, at the stated load averages.",
        "They are host-specific CPU measurements, not portable figures, and they "
        "do not predict GPU, NCCL, multi-node or production DDP performance.",
        "The labs used no GPU, no CUDA and no NCCL, and they ran on one host only.",
        "CI job `distributed-cpu-lab` runs the bucketing tests on Linux with "
        "CPU-only torch.",
        f"Its timeout is now {TIMEOUT_MINUTES} minutes.",
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs with these "
        "tests on 2026-12-06.",
        "Ajay must still train a model with DDP on 2 GPUs with NCCL, measure the "
        "scaling efficiency and explain why it is not 2x.",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  distributed-cpu-lab:\n" in workflow
    codes = (
        ddp_bucket_cli.EXIT_OK,
        ddp_bucket_cli.EXIT_REJECTED,
        ddp_bucket_cli.EXIT_INVALID,
        ddp_bucket_cli.EXIT_UNAVAILABLE,
    )
    assert codes == (0, 1, 2, 3)
    assert (
        "They exit 3 when the host cannot run the lab. Then `run` writes nothing."
        in (section)
    )
    for flag in ("nccl_used", "gpu_used"):
        assert MEASUREMENT_BOUNDARY[flag] is False, flag


def test_the_day_84_row_keeps_the_talks_and_the_gpu_run_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 84 |")]
    _, code, lecture, manual = [cell.strip() for cell in row.strip("|").split("|")]
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)

    for part in (
        "An exact simulator of how DDP in torch 2.15.0 puts gradients into "
        "buckets, checked against real DDP on 2 gloo ranks in 30 cases, present.",
        "One pinned DDP scaling run with 1, 2 and 4 CPU processes over gloo",
        "No GPU, CUDA, NCCL or multi-node measurement present.",
    ):
        assert part in code, part
    assert lecture == (
        "PyTorch Distributed and the Sharcnet FSDP talk pending user confirmation"
    )
    assert manual.startswith("DDP training on 2 GPUs with NCCL pending.")
    assert "A read of the first CI logs of the bucketing and FSDP tests" in manual
    assert manual.endswith(" pending")
    assert updated >= "2026-11-28"
