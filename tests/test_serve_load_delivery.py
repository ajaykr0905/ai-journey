"""The load-test half of the Day 87 README section and the progress row.

Each README command must be a guide command. Each README table must be the
guide table with the same header, and a latency table must also keep the
device and the load averages of the paragraph before it. Each README
sentence with a number must state the value of its guide sentence or of the
pinned config. The guide tests hold the guide to the pinned run. The progress
row must keep the talks and the load test of a real vLLM server pending.
"""

import re
import shlex
import tomllib
from pathlib import Path

from ai_journey import serve_load_cli
from ai_journey.serve_load_config import load_config

ROOT = Path(__file__).resolve().parents[1]
HEADING = "\n## Simulate prefix caching and load-test the local decode loop\n"
GUIDE = "docs/serve-load-test-lab.md"
PINNED = Path("config/day-87-serve-load.json")
REPORT = Path("/tmp/day-87-serve-load.json")
COMMAND = "ai-journey-serve-load"
STARTS = [["python", "-m", serve_load_cli.__name__], [COMMAND]]
LATENCY = [
    "Batch size",
    "TTFT median",
    "TTFT p90",
    "TTFT IQR",
    "TPOT median",
    "TPOT p90",
    "TPOT IQR",
    "Latency median",
    "Latency p90",
    "Latency IQR",
]
THROUGHPUT = [
    "Side",
    "Output tokens per tick",
    "Wall median (ms)",
    "Wall IQR (ms)",
    "Output tokens/s",
    "Slower and faster quarter",
]
COST = [
    "Side",
    "Output tokens per hour",
    "USD per million output tokens at 3.673 USD/h",
    "USD per million output tokens at 0.562 USD/h",
]
DEVICES = ("CPU, one thread.", "MPS on the Apple GPU.")
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (
        "The served model is a seeded, untrained decoder of 3,454,464 parameters.",
        "It serves a seeded, untrained decoder of 3,454,464 parameters",
    ),
    (
        "The load is 64 seeded requests in a closed loop.",
        "It sends 64 seeded requests in a closed loop at batch sizes 1, 4 and 16",
    ),
    (
        "The pinned run started on 2026-12-04 at 02:50 IST, under the shared timing "
        "lock.",
        "The pinned run started on 2026-12-04 at 02:50 IST at commit `f456515e`, "
        "under the shared timing lock.",
    ),
    (
        "The `uptime` command printed load averages of 4.74, 4.77 and 4.39 before "
        "the run, and 4.54, 4.72 and 4.40 after it. Other jobs made that load.",
    )
    * 2,
    (
        "The run checked 48 passes with no mismatch.",
        "it checked 48 passes with no mismatch.",
    ),
    (
        "The CPU beat MPS at each batch size in this run, by 4.47 times at batch "
        "size 1 and 2.96 times at batch size 16.",
    )
    * 2,
    (
        "With a model of this size, these numbers show the step costs of this "
        "loop, not the peak rate of either device.",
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

    assert project["project"]["scripts"][COMMAND] == "ai_journey.serve_load_cli:main"
    assert readme and all(argv in commands(guide(), STARTS) for argv in readme)
    run, verify = (serve_load_cli.build_parser().parse_args(argv) for argv in readme)
    assert (run.command, verify.command) == ("run", "verify")
    assert run.config == verify.config == PINNED
    assert run.output == verify.report == REPORT
    assert run.require_mps is True


def test_each_readme_table_is_the_guide_table_of_its_device():
    readme = tables(readme_section())
    guided = tables(guide())

    for device in DEVICES:
        (mine,) = [
            (before, rows)
            for before, head, rows in readme
            if head == LATENCY and before.startswith(device)
        ]
        (stated,) = [
            (before, rows)
            for before, head, rows in guided
            if head == LATENCY and before.startswith(device)
        ]
        # The same device, the same load averages and the same rows.
        assert mine == stated, device
    for header in (THROUGHPUT, COST):
        (mine,) = [rows for _, head, rows in readme if head == header]
        (stated,) = [rows for _, head, rows in guided if head == header]
        assert mine == stated, header


def test_each_readme_figure_is_the_value_its_guide_or_config_states():
    section = flat(readme_section())
    text = flat(guide())
    config = load_config(ROOT / PINNED)

    for mine, *stated in FIGURES:
        assert mine in section, mine
        for words in stated:
            assert words in text, words
    assert config.requests.count == 64
    assert config.load.batch_sizes == (1, 4, 16)
    assert {price.key: price.usd_per_hour.value for price in config.prices} == {
        "azure-nc24ads-a100-v4": "3.673",
        "azure-d16ps-v6": "0.562",
    }
    assert (
        "They are 3.673 USD for `Standard_NC24ads_A100_v4` and 0.562 USD for "
        "`Standard_D16ps_v6`, both in `eastus`."
    ) in section
    assert "read on 2026-12-04" in config.statement and "read on 2026-12-04." in (
        section
    )


def test_readme_states_the_ci_job_and_boundary_of_the_load_test():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "The load-test numbers come from one Python process on one shared host, at "
        "the stated load averages.",
        "They are host-specific CPU and Apple GPU (MPS) measurements, not portable "
        "figures.",
        "No HTTP server, tokenizer, vLLM, CUDA, NVIDIA GPU or cloud instance took "
        "part.",
        "This host is not either instance.",
        "It shows the arithmetic, not the cost of a token on that instance:",
        "CI job `serve-load-contracts` runs the load-test tests on Linux with "
        "CPU-only torch.",
        "It runs one tiny CPU load test for correctness only, and it verifies the "
        "recorded report.",
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs with the Day "
        "87 files on 2026-12-06.",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  serve-load-contracts:\n" in workflow
    codes = (
        serve_load_cli.EXIT_OK,
        serve_load_cli.EXIT_REJECTED,
        serve_load_cli.EXIT_INVALID,
        serve_load_cli.EXIT_UNAVAILABLE,
        serve_load_cli.EXIT_INTERRUPTED,
    )
    assert codes == (0, 1, 2, 3, 130)
    assert (
        "They exit 3 when the host lacks torch, or MPS when the run requires it, "
        "and 130 after a SIGINT."
    ) in section
    for claim in (
        "vllm=false",
        "cuda=false",
        "nvidia_gpu=false",
        "cloud_instance=false",
    ):
        assert claim in serve_load_cli.CLAIMS.split(), claim


def test_the_day_87_row_keeps_the_real_vllm_load_test_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 87 |")]
    _, code, lecture, manual = [cell.strip() for cell in row.strip("|").split("|")]

    for part in (
        "A closed-loop load test of the batched KV-cache decode loop of this "
        "repository present.",
        "The test runs on the CPU and the Apple GPU at batch sizes 1, 4 and 16.",
        "TTFT, TPOT, output tokens per second and the cost arithmetic of two "
        "declared prices present.",
        "Sealed reports, independent verifiers, installed commands, and CI gates "
        "present.",
    ):
        assert part in code, part
    assert lecture.endswith(" pending user confirmation")
    assert manual.startswith(
        "A load test of a real vLLM server at 3 batch sizes, with TTFT, tokens/sec "
        "and cost per million tokens, pending."
    )
    assert "A read of the first log of the serve-load CI job pending" in manual
    assert manual.endswith(" pending")
    text = flat(guide())
    assert "Ajay must still watch the two Office Hours sessions." in text
    assert "Ajay must still start a real vLLM server on a GPU instance." in text
