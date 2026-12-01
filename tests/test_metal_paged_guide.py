import json
import re
import shlex
from pathlib import Path

from ai_journey import gpu_ceiling_cli, metal_paged_cli
from ai_journey.metal_paged_config import load_config
from ai_journey.metal_paged_memory import COUNTERS_MEASURE
from ai_journey.metal_paged_plan import DECLARED, PLAN, plan_sha256
from ai_journey.metal_paged_report import GPU_ONLY, MEASUREMENT_BOUNDARY
from ai_journey.metal_paged_source import KERNELS, PROBE_EXP, library_sha256
from test_metal_paged_recorded import RECORDED_REPORT_JSON

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "metal-paged-attention-lab.md"
PAGED = ["python", "-m", "ai_journey.metal_paged_cli"]
CEILINGS = ["python", "-m", "ai_journey.gpu_ceiling_cli"]
PINNED = "config/day-86-metal-paged.json"
VERDICTS = {"none": "no_clear_difference", "slower": "slower", "faster": "faster"}


def guide():
    return GUIDE.read_text(encoding="utf-8")


def flat(text):
    return " ".join(text.split())


def documented(text, command):
    found = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            if words[: len(command)] == command:
                found.append(words[len(command) :])
    return found


def table(marker):
    """The rows of the first table at or after a marker, as lists of cells."""

    text = guide()
    lines = text[text.index(marker) :].splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("| "))
    rows = []
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def test_documented_commands_parse_and_operate_the_pinned_config():
    text = guide()
    run, verify = (
        metal_paged_cli.build_parser().parse_args(argv)
        for argv in documented(text, PAGED)
    )
    (ceiling_argv,) = documented(text, CEILINGS)
    ceilings = gpu_ceiling_cli.build_parser().parse_args(ceiling_argv)

    assert (run.command, verify.command) == ("run", "verify")
    assert str(run.config) == str(verify.config) == PINNED
    assert verify.report == run.output
    assert run.ceilings == verify.ceilings == ceilings.output
    assert str(ceilings.config) == "config/day-74-gpu-ceilings.json"
    load_config(ROOT / PINNED)
    assert f"the program name `{metal_paged_cli.PROG}`" in flat(text)


def test_the_guide_names_the_digests_and_predictions_of_the_code():
    text = guide()

    for name, kernel in KERNELS.items():
        if name != PROBE_EXP:
            assert f"| `{name}` | {kernel.group_size} |" in text
            assert kernel.source_sha256 in text
    assert library_sha256() in text
    assert plan_sha256() in text
    for step in PLAN:
        batches = ", ".join(map(str, step.batches))
        assert f"| `{step.step}` |" in text
        assert f"| {batches} | {' or '.join(step.predicted)} |" in text


def test_the_guide_states_the_declared_numbers_of_the_paper_as_inputs():
    text = flat(guide())

    for entry in DECLARED:
        number = entry["value"].removesuffix(" higher").removesuffix(" tokens")
        assert number in text
    assert "as declared inputs with their source, not as results of this host" in text
    assert "Ajay must still check them against the SOSP paper and the talks." in text


def test_the_guide_states_the_exit_codes_prefixes_and_memory_limits():
    text = flat(guide())

    for phrase in (
        "- 0: the command succeeded.",
        "- 3: this host cannot run Metal kernels through PyTorch",
        "`apple_gpu_metal_measurement`",
        "`metal_paged_measurement=`",
        "`metal_paged_synthetic_timing=`",
        "A buffer that lives and dies between two polls.",
        "Which allocated bytes hold a token.",
        "They cannot show that a kernel never loaded such an address",
    ):
        assert phrase in text


def test_the_verdict_table_agrees_with_the_stated_counts():
    rows = table("### The verdict table")
    held = judged = 0
    counts = []
    for column, step in enumerate(PLAN, start=1):
        cells = [row[column] for row in rows if row[column] != "-"]
        verdicts = [VERDICTS[cell.split()[1]] for cell in cells]
        good = sum(verdict in step.predicted for verdict in verdicts)
        counts.append((good, len(cells)))
        held, judged = held + good, judged + len(cells)

    assert len(rows) == 14
    assert counts == [(14, 14), (14, 14), (0, 6), (3, 3), (2, 14)]
    text = flat(guide())
    assert f"The predictions held at {held} of {judged} step results" in text
    assert "missed at 6 of 6 points" in text


def test_the_memory_table_agrees_with_its_token_shares():
    rows = table("| Side | KV | Live growth |")
    tokens = 29379

    assert [row[0] for row in rows] == [
        "P1 at 8",
        "P1 at 16",
        "P1 at 32",
        "C1",
        "PyTorch",
    ]
    for row in rows:
        assert f"{tokens / int(row[4]):.3f}" == row[5]
    contiguous = float(rows[3][1])
    shares = [f"{float(row[1]) / contiguous:.3f}" for row in rows[:3]]
    assert f"need {shares[0]}, {shares[1]} and {shares[2]} of the contiguous" in flat(
        guide()
    )


def test_the_guide_states_when_the_memory_counters_are_read():
    """The peak holds one reading after the call; PyTorch allocates its output."""

    text = flat(guide())

    assert "polls both counters while the call runs" not in text
    for phrase in (
        "A kernel side also allocates its output before the call.",
        "The PyTorch call allocates its own output.",
        "After the call, the run reads both counters one more time, and the peak "
        "and the poll count include that reading.",
        "So the live growth of the PyTorch side does not include its output.",
    ):
        assert phrase in text
    assert "one more reading after the call ends" in COUNTERS_MEASURE
    assert "the PyTorch call allocates its own output" in COUNTERS_MEASURE


def test_the_guide_lists_every_field_that_only_the_gpu_runs_saw():
    """The list of the guide has one entry for each entry of ``GPU_ONLY``."""

    text = flat(guide())
    part = text[
        text.index("only the GPU runs saw:") : text.index(
            "The report holds the same list"
        )
    ]

    assert part.count(" - ") == len(GPU_ONLY)
    assert "- The elapsed time of the run." in part
    assert "Only `--ceilings` checks them against the ceiling report." in part


def test_the_guide_describes_the_recorded_report_of_the_test_suite():
    text = flat(guide())
    hypotheses = json.loads(RECORDED_REPORT_JSON)["summary"]["hypotheses"]

    assert "It ran on 2026-12-01 at 17:26 IST." in text
    assert "Two of its seven predictions missed" in text
    assert sum(record["missed"] for record in hypotheses.values()) == 2
    assert sum(record["held"] + record["missed"] for record in hypotheses.values()) == 7


def test_the_guide_keeps_the_evidence_boundary_and_the_learner_work_honest():
    text = flat(guide())

    for phrase in (
        "Ajay must still watch both talks.",
        "This guide does not summarize the talks",
        "this lab does not run vLLM",
        "Ajay must still install vLLM and serve a 1B model locally with it.",
        "It cannot prove that a timing was observed or that a GPU ran.",
        "This branch adds no CI job.",
    ):
        assert phrase in text
    assert MEASUREMENT_BOUNDARY["vllm_executed"] is False
    for claim in ("vLLM ran", "CUDA kernel ran", "on an NVIDIA GPU we", "occupancy of"):
        assert claim not in text
    assert ";" not in re.sub(r"```.*?```|`[^`]*`", "", guide(), flags=re.DOTALL)
