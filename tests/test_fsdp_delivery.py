"""The FSDP half of the Day 84 README section and the progress row.

Each README command must be a guide command. Each README row of the memory
table must be the model output for the pinned config and a row of the guide
table. The README must say that this table covers the Day 85 memory task
for model states, and that the Day 85 talks are still pending. The progress
row must keep the talks and the learner's own work pending.
"""

import re
import shlex
import tomllib
from decimal import Decimal
from pathlib import Path

from ai_journey import fsdp_cli
from ai_journey.fsdp_config import STRATEGIES, load_config
from ai_journey.fsdp_memory import gigabyte_text, rank_states

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Check DDP gradient buckets and model ZeRO memory on one CPU\n"
GUIDE = "docs/fsdp-sharding-lab.md"
PINNED = Path("config/day-84-fsdp-model.json")
COMMAND = "ai-journey-fsdp"
STARTS = [["python", "-m", fsdp_cli.__name__], [COMMAND]]
MEMORY = "| Parameters | World size | DDP | ZeRO-1 | ZeRO-2 | ZeRO-3 |"
# Each README sentence, with the guide sentence that states the same value.
FIGURES = (
    (
        "Section 3.1 of the ZeRO paper (arXiv:1910.02054) gives the bytes for "
        "mixed-precision training with Adam.",
        "(arXiv:1910.02054) gives the bytes for mixed-precision training with Adam.",
    ),
    ("The total is 16 bytes for each parameter.",) * 2,
    (
        "The model gives the 4 values of Figure 1 and the 54 values of Table 1 of "
        "the paper. Each printed value is within one unit of its last printed "
        "digit of the model value.",
    )
    * 2,
    (
        "ZeRO-3 sends 1.5 times the ring volume of DDP for each step at every "
        "world size.",
        "That is 3 (N - 1) / N x Psi, 1.5 times DDP at every N.",
    ),
    (
        "The sharding check ran on 2026-11-28 at 14:36 IST with torch 2.15.0 in "
        "CPU processes with gloo.",
        "One run on this host on 2026-11-28 at 14:36 IST used torch 2.15.0 on CPU "
        "with gloo.",
    ),
    (
        "All 54 rank records matched the simulation: 12 at world size 2, 18 at "
        "world size 3 and 24 at world size 4.",
    )
    * 2,
    (
        "The load averages were 8.15, 8.97 and 8.97 before the run and 9.42, 9.20 "
        "and 9.05 after it.",
    )
    * 2,
    (
        "The report digest is `a6bb20bc`.",
        "`a6bb20bcd95b33cac0383fdbc500d379ce7db0244755f42e0b2c4b4281b889b5`",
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


def short(value):
    """A model GB value without the zeros at its end, as the README writes it."""

    return format(Decimal(value).normalize(), "f")


def test_each_readme_command_is_a_guide_command_and_chains():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = commands(readme_section())

    assert project["project"]["scripts"][COMMAND] == "ai_journey.fsdp_cli:main"
    assert readme and all(argv in commands(guide()) for argv in readme)
    parsed = [fsdp_cli.build_parser().parse_args(argv) for argv in readme]
    assert [item.command for item in parsed] == ["model", "verify", "shard", "verify"]
    assert {item.config for item in parsed} == {PINNED}
    assert parsed[1].report == parsed[0].output
    assert parsed[3].report == parsed[2].output


def test_the_readme_memory_rows_are_the_model_and_guide_rows():
    config = load_config(ROOT / PINNED)
    readme = rows(readme_section(), MEMORY)
    sizes = {size.label: size for size in config.model_sizes}

    assert [row[0] for row in readme[::2]] == list(sizes)
    assert {row[1] for row in readme} == {"8", "64"}
    for row in readme:
        size, world = sizes[row[0]], int(row[1])
        assert row[2:] == [
            gigabyte_text(
                config, rank_states(config, key, size.parameters, world).padded_bytes
            )
            for key in STRATEGIES
        ], row
        assert row in rows(guide(), MEMORY), row
    states = config.model_states
    assert [
        states.bytes_per_parameter(family)
        for family in ("parameters", "gradients", "optimizer_states")
    ] == [2, 2, 12]
    assert (
        "Each parameter has 2 bytes of fp16 parameters, 2 bytes of fp16 gradients "
        "and 12 bytes of fp32 optimizer states."
    ) in flat(readme_section())


def test_the_readme_covers_the_day_85_memory_task_and_keeps_its_talks_pending():
    config = load_config(ROOT / PINNED)
    (seven,) = [size for size in config.model_sizes if size.label == "7B"]
    values = [
        short(
            gigabyte_text(
                config, rank_states(config, key, seven.parameters, 8).padded_bytes
            )
        )
        for key in STRATEGIES
    ]
    section = flat(readme_section())

    assert seven.parameters == 7 * 10**9
    assert values == ["112", "38.5", "26.25", "14"]
    for phrase in (
        "The Day 85 hands-on task asks for the memory budget of a 7B model with "
        "Adam. The 7B rows of this Day 84 table cover that task for model states.",
        f"With DDP, each rank holds {values[0]} GB. On 8 ranks, ZeRO stages 1, 2 "
        f"and 3 hold {values[1]}, {values[2]} and {values[3]} GB on each rank.",
        "The Day 85 talks are still pending.",
        "It does not include activations, temporary buffers, fragmentation or the "
        "CUDA context.",
    ):
        assert phrase in section, phrase


def test_each_readme_figure_is_the_value_its_guide_states():
    section = flat(readme_section())
    text = flat(guide())

    for mine, stated in FIGURES:
        assert mine in section, mine
        assert stated in text, stated


def test_readme_states_the_ci_job_and_the_boundary_of_the_fsdp_lab():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "The ZeRO bytes are a model of the declared inputs of the paper.",
        "This table is a model of declared inputs, not a measurement.",
        "The sharding check shows the layout of the shards only.",
        "The run measured no time and no memory size.",
        "CI job `fsdp-model-contracts` runs the FSDP tests on Linux with CPU-only "
        "torch. It fails on a skip that it does not explain.",
        "Then it runs the installed `model`, `shard` and `verify` commands.",
        "Ajay must still watch the Sharcnet talk",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  fsdp-model-contracts:\n" in workflow
    codes = (
        fsdp_cli.EXIT_OK,
        fsdp_cli.EXIT_REJECTED,
        fsdp_cli.EXIT_INVALID,
        fsdp_cli.EXIT_UNAVAILABLE,
    )
    assert codes == (0, 1, 2, 3)
    assert (
        "They exit 3 when the host cannot run torch FSDP on CPU with gloo. Then "
        "`shard` writes nothing."
    ) in section


def test_the_day_84_row_keeps_the_fsdp_work_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 84 |")]
    _, code, lecture, manual = [cell.strip() for cell in row.strip("|").split("|")]

    for part in (
        "A declared per-rank model-state memory model of DDP and ZeRO stages 1 to 3 "
        "from the ZeRO paper present.",
        "A ring volume model of one step present.",
        "An FSDP1 and FSDP2 shard simulator, checked against torch FSDP in CPU "
        "processes with gloo, present.",
        "Sealed reports, independent verifiers, installed commands, and CI gates "
        "present.",
    ):
        assert part in code, part
    assert "Sharcnet FSDP talk pending user confirmation" in lecture
    assert "own explanation of why it is not 2x pending" in manual
    assert manual.endswith(" pending")
