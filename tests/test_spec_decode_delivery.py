"""The measured half of the Day 88 README section and the progress row.

Each README command of the lab must be a guide command. Each README table of
the lab must be the guide table with the same header, and the paragraph
before the acceptance table must be the guide paragraph. Each README
sentence with a number must state the value of its guide sentence or of
the pinned config. The guide tests hold the guide to the pinned run. The
progress row must follow the Day 87 row. It must keep the talks and the use
of speculative decoding in a real vLLM server pending, with no sentence over
25 words.
"""

import re
import shlex
import tomllib
from pathlib import Path

from ai_journey import spec_decode_cli
from ai_journey.spec_decode_config import load_config, parameter_count

ROOT = Path(__file__).resolve().parents[1]
HEADING = (
    "\n## Measure speculative decoding on the local decode loop and model its gain\n"
)
GUIDE = "docs/speculative-decoding-lab.md"
PINNED = Path("config/day-88-spec-decode.json")
REPORT = Path("/tmp/day-88-spec-decode.json")
COMMAND = "ai-journey-spec-decode"
STARTS = [["python", "-m", spec_decode_cli.__name__], [COMMAND]]
ACCEPTANCE = [
    "Side",
    "Steps",
    "Verify steps",
    "Drafted",
    "Accepted",
    "Acceptance rate",
    "Mean acceptance length",
    "Tokens per step",
]
SPEEDUP = [
    "Side",
    "Tokens per step",
    "Draft cost",
    "Verify cost",
    "Step cost",
    "Speedup",
    "End-to-end speedup",
]
PINNED_RUN = (
    "The pinned run started on 2026-12-05 at 17:39 IST under the shared timing lock."
)
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (
        "A seeded, untrained target decoder of 3,454,464 parameters decodes plain "
        "and with two drafters.",
        "A seeded, untrained target decoder of 3,454,464 parameters decodes "
        "greedily with a KV cache",
    ),
    (
        "One drafter is a seeded, untrained draft decoder of 123,840 parameters.",
        "One is a seeded, untrained draft decoder of 123,840 parameters.",
    ),
    (
        "The run times plain decoding and each drafter at k = 2, 4 and 8, on the "
        "CPU and on the Apple GPU through MPS.",
    )
    * 2,
    ("The mix holds 16 requests.",) * 2,
    (PINNED_RUN,) * 2,
    (
        "The `uptime` command printed load averages of 2.82, 3.14 and 3.06 before "
        "the run, and 2.80, 3.12 and 3.06 after it. Other jobs made that load.",
    )
    * 2,
    (
        "The run compared the tokens of 112 passes with plain greedy decoding, with "
        "no mismatch.",
        "It compared the tokens of 112 passes with plain greedy decoding, with no "
        "mismatch.",
    ),
    ("In the pinned run, the draft model accepted 1 of 1,392 drafts at k = 2.",) * 2,
    (
        "On MPS, the speedup of `mps-ngram-k2` is 1.0023. That is break-even, not "
        "a gain.",
        "so its speedup is 1.0023. That is break-even, not a gain.",
    ),
    (
        "A later run of the pinned config started on 2026-12-05 at 18:13 IST under "
        "the timing lock.",
    )
    * 2,
    (
        "The `uptime` command printed load averages of 2.15, 1.98 and 2.30 before "
        "it, and 2.73, 2.29 and 2.36 after it.",
    )
    * 2,
    (
        "Its speedup of `mps-ngram-k2` was 0.9812, and each other speedup was lower "
        "than in the pinned run too.",
    )
    * 2,
    ("So no side is clearly faster than plain decoding on this host.",) * 2,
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


def day_88_row():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    (row,) = [line for line in progress.splitlines() if line.startswith("| 88 |")]
    return progress, [cell.strip() for cell in row.strip("|").split("|")]


def test_each_readme_command_is_a_guide_command_and_chains():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = commands(readme_section(), [[COMMAND]])

    assert project["project"]["scripts"][COMMAND] == "ai_journey.spec_decode_cli:main"
    assert readme and all(argv in commands(guide(), STARTS) for argv in readme)
    run, verify = (spec_decode_cli.build_parser().parse_args(argv) for argv in readme)
    assert (run.command, verify.command) == ("run", "verify")
    assert run.config == verify.config == PINNED
    assert run.output == verify.report == REPORT
    assert run.require_mps is True
    # The guide shows each command as a module, not as the installed name.
    assert commands(guide(), STARTS[:1]) == readme
    assert (
        "The two guides show the same commands in the form "
        "`python -m ai_journey.<module>`."
    ) in flat(readme_section())


def test_each_readme_table_is_the_guide_table_with_its_header():
    readme = tables(readme_section())
    guided = tables(guide())

    for header in (ACCEPTANCE, SPEEDUP):
        (mine,) = [(before, rows) for before, head, rows in readme if head == header]
        (stated,) = [(before, rows) for before, head, rows in guided if head == header]
        assert mine[1] == stated[1], header
    (acceptance,) = [before for before, head, _ in readme if head == ACCEPTANCE]
    (stated,) = [before for before, head, _ in guided if head == ACCEPTANCE]
    assert acceptance == stated
    # The speedup table follows the pinned run and its load averages.
    section = flat(readme_section())
    assert section.index(PINNED_RUN) < section.index("| Side | Tokens per step |")
    assert "Each value comes from the pinned run, at the load averages above:" in (
        section
    )


def test_each_readme_figure_is_the_value_its_guide_or_config_states():
    section = flat(readme_section())
    text = flat(guide())
    config = load_config(ROOT / PINNED)

    for mine, *stated in FIGURES:
        assert mine in section, mine
        for words in stated:
            assert words in text, words
    assert parameter_count(config.target) == 3_454_464
    assert parameter_count(config.draft) == 123_840
    assert config.requests.count == 16
    assert config.load.draft_tokens == (2, 4, 8)
    assert config.load.devices == ("cpu", "mps")


def test_readme_states_the_ci_job_and_boundary_of_the_measured_lab():
    section = flat(readme_section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for phrase in (
        "These acceptance rates say nothing about a trained draft model or about "
        "real text.",
        "Evidence boundary: the measured lab ran small, seeded, untrained models in "
        "one Python process on one shared host, at the stated load averages.",
        "Its numbers are host-specific CPU and Apple GPU (MPS) measurements, not "
        "portable figures.",
        "It ran no vLLM, no GPU server, no CUDA and no NVIDIA GPU.",
        "CI job `spec-decode-contracts` runs the speculative decoding tests on "
        "Linux with CPU-only torch.",
        "Its installed run of the documented command requires MPS, so it must exit "
        "3 there.",
        "Then one tiny CPU run tests correctness only.",
        "CI run 47670874153 on commit `09ad4e7d` passed both jobs with the Day "
        "88 files on 2026-12-06.",
        f"({GUIDE})",
    ):
        assert phrase in section, phrase
    assert "\n  spec-decode-contracts:\n" in workflow
    for phrase in (
        "The lab ran small, seeded, untrained models in one Python process on "
        "this host.",
        "It ran no vLLM, no GPU server, no CUDA and no NVIDIA GPU.",
        "These acceptance rates say nothing about a trained draft model or about "
        "real text.",
    ):
        assert phrase in flat(guide()), phrase
    codes = (
        spec_decode_cli.EXIT_OK,
        spec_decode_cli.EXIT_REJECTED,
        spec_decode_cli.EXIT_INVALID,
        spec_decode_cli.EXIT_UNAVAILABLE,
        spec_decode_cli.EXIT_INTERRUPTED,
    )
    assert codes == (0, 1, 2, 3, 130)
    assert (
        "They exit 3 when the host lacks torch or `os.getloadavg`, or MPS when the "
        "run requires it, and 130 after a SIGINT."
    ) in section
    assert (
        "A run also exits 2 when its tokens differ from plain greedy decoding or a "
        "trace changes."
    ) in section
    assert (
        "A run also gives 2 when its tokens differ from plain greedy decoding or a "
        "trace changes."
    ) in flat(guide())
    for claim in ("vllm=false", "cuda=false", "nvidia_gpu=false"):
        assert claim in spec_decode_cli.CLAIMS.split(), claim


def test_the_day_88_row_keeps_the_real_vllm_work_pending():
    progress, (day, code, lecture, manual) = day_88_row()
    days = [
        line.split("|")[1].strip()
        for line in progress.splitlines()
        if line.startswith("| ")
    ]

    assert days[days.index("87") + 1] == day == "88"
    for part in (
        "Greedy speculative decoding on the KV-cache decode loop of this "
        "repository, with a seeded draft model and n-gram prompt lookup, present.",
        "Each run compares every output with plain greedy decoding, token for "
        "token.",
        "Timed CPU and Apple GPU runs at k = 2, 4 and 8, with acceptance rates and "
        "speedups, present.",
        "No measured side was clearly faster than plain decoding on this host.",
        "Sealed reports, independent verifiers, installed commands, and CI gates "
        "present.",
        "No vLLM, CUDA or NVIDIA GPU result present.",
    ):
        assert part in code, part
    assert lecture == (
        "GPU MODE Lecture 22 and the vLLM Office Hours session on speculative "
        "decoding pending user confirmation"
    )
    assert manual.startswith(
        "Enabling speculative decoding in a real vLLM server and measuring the "
        "latency gain on the learner's own workload pending."
    )
    assert "A read of the first logs of both CI jobs pending" in manual
    assert manual.endswith(" pending")
    (updated,) = re.findall(r"^Last updated: (\d{4}-\d{2}-\d{2})$", progress, re.M)
    assert updated >= "2026-12-06"
    text = flat(guide())
    assert "So no side is clearly faster than plain decoding on this host." in text
    assert "Ajay must still watch both talks." in text
    assert "Ajay must still enable speculative decoding in a real vLLM server" in text


def test_no_sentence_of_the_day_88_row_has_more_than_25_words():
    _, row = day_88_row()

    for cell in row:
        for sentence in re.split(r"(?<=[.!?])\s+", cell):
            assert len(sentence.split()) <= 25, sentence
