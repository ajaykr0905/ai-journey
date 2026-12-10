"""The platform release half of the Day 90 README section and the progress row.

Each README command of the release must be a guide command. Each README
sentence with a number must state the value of its guide sentence, guide
table row or guide output line. The guide tests hold the guide to the code
and to the recorded audit. The progress row must keep the personal work and
the GPU serving gaps pending.
"""

import re
import tomllib
from pathlib import Path

from ai_journey import platform_release_cli
from ai_journey.platform_release_gates import load_definition
from test_platform_release_recorded import RECORDED_SHA256
from test_radix_cache_delivery import commands, flat

ROOT = Path(__file__).resolve().parents[1]
HEADING = (
    "\n## Check the inference platform release and count the first 90 days in " "git\n"
)
PREVIOUS = (
    "\n## Model a radix prefix cache and measure prefix KV reuse on the local "
    "serving path\n"
)
GUIDE = "docs/inference-platform-release.md"
RETRO_GUIDE = "docs/retrospective-90-days.md"
COMMAND = "ai-journey-platform"
MODULE = ["python", "-m", platform_release_cli.__name__]
DONE = ROOT / "config/day-90-definition-of-done.json"
WHEEL = "2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d"
TITLE = "Check the inference platform release and count the first 90 days in git"
# Each README sentence, then the guide text that states the same value.
FIGURES = (
    (
        "Project 3 is a set of separate labs from Days 48, 70, 73 and 86 to 89, "
        "not one program.",
        "It is a set of separate labs from Days 48, 70, 73 and 86 to 89, not one "
        "program.",
    ),
    (
        "A test pins one real audit of commit `bcbe8a37`. No recorded audit is of "
        "the last commit of this release.",
        "A test pins one real audit of commit `bcbe8a37`.",
        "So no recorded audit is of the last commit of this release.",
    ),
    (
        "The audit ran on 2026-12-07 under the shared timing lock of the host.",
        "The audit ran on 2026-12-07 under the shared timing lock of the host.",
    ),
    (
        "The host was an Apple M3 Pro with 11 CPUs and macOS, and the audit Python "
        "was CPython 3.11.14.",
        "| CPU | Apple M3 Pro, arm64, 11 CPUs |",
        "| System | Darwin 27.2.0, `macOS-27.2.1-arm64-arm-64bit` |",
        "| Audit Python | CPython 3.11.14 in a venv |",
    ),
    (
        "All 29 steps passed, and all 14 pinned seals matched.",
        "All 29 steps passed, and all 14 pinned seals matched.",
    ),
    (
        f"The report seal is `{RECORDED_SHA256}`.",
        f"platform_audit={RECORDED_SHA256} steps=29 passed=29 failed=0 skipped=0",
    ),
    (
        f"The SHA-256 of the wheel file is `{WHEEL}`. A second audit of the same "
        "commit built a wheel with the same SHA-256.",
        f"The SHA-256 of the wheel file is `{WHEEL}`.",
        "Its wheel has the same SHA-256, so the two builds of the commit gave the "
        "same wheel on this host.",
    ),
    (
        "In this checkout, `gates` scores 3 conditions as met, 5 as partly met and "
        "2 as not met. All 61 evidence items are present.",
        "gates conditions=10 met=3 partly_met=5 not_met=2 evidence=61/61 missing=0 "
        "holds=true",
    ),
    (
        'Condition 4, "Real multi-GPU run on NVIDIA GPUs", and condition 5, "Serve '
        'a model with vLLM or SGLang", stay not met.',
        "| 4 | Real multi-GPU run on NVIDIA GPUs | not-met |",
        "| 5 | Serve a model with vLLM or SGLang | not-met |",
        "Conditions 4 and 5 stay not met.",
    ),
    (
        "The demo on 2026-12-07 at 08:18 UTC passed in 2.65 s. The server got a "
        "SIGKILL after 16 acknowledged requests, and all 48 requests succeeded.",
        "The demo on 2026-12-07 at 08:18 UTC printed these lines",
        "platform_demo passed=true seconds=2.65",
        "demo fault: signal=SIGKILL after_acknowledged=16 server_lifetimes=2",
        "demo serving: requests=48 succeeded=48 failed=0",
    ),
)
# Each README statement of the boundary and the open work, then its guide text.
BOUNDARY = (
    (
        "Evidence boundary: the four platform commands use no GPU and start no "
        "vLLM, SGLang or cloud instance.",
        "The four commands use no GPU and start no vLLM, SGLang or cloud instance.",
    ),
    (
        "One macOS host ran the clean-environment audit, with CPU code paths only. "
        "No Linux host ran it.",
        "One macOS host ran the clean-environment audit, with CPU code paths only. "
        "No Linux host ran it.",
    ),
    (
        "The new venv had no torch, so the audit did not measure the engines again.",
        "The new environment has no torch, so the audit does not measure the "
        "engines again.",
    ),
    (
        'The release report quotes the Project 1 guide. It says: "The current '
        "environment does not provide the required real NVIDIA multi-GPU run, "
        'utilization and memory measurements, or distributed worker-failure trace."',
        'From `docs/project1-release.md`: "The current environment does not '
        "provide the required real NVIDIA multi-GPU run, utilization and memory "
        'measurements, or distributed worker-failure trace."',
    ),
    (
        'It also says: "The repository has bounded serving controls and CPU '
        "measurements, but no verified vLLM or SGLang deployment on supported GPU "
        'hardware."',
        'From `docs/project1-release.md`: "The repository has bounded serving '
        "controls and CPU measurements, but no verified vLLM or SGLang deployment "
        'on supported GPU hardware."',
    ),
    (
        "No lockfile, container or constraints file pins the build tools or the "
        "Python. The repository has no public release tag.",
        "No lockfile, container or constraints file pins the build tools or the "
        "Python.",
        "The repository has no public release tag.",
    ),
)


def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def section():
    text = readme()
    assert text.count(HEADING) == 1
    return text.split(HEADING, 1)[1].split("\n## ", 1)[0]


def guide():
    return flat((ROOT / GUIDE).read_text(encoding="utf-8"))


def test_the_section_follows_the_day_89_section_and_ends_before_project_1():
    text = readme()

    assert text.index(PREVIOUS) < text.index(HEADING)
    assert text.index(HEADING) < text.index("\n## Project 1 release status\n")
    assert section().strip().split("\n\n", 1)[0].startswith("The Day 90 labs ")


def test_the_daily_map_and_the_intro_name_day_90():
    intro = flat(readme().split("\n## ", 1)[0])

    assert f"| 90 | 2026-12-03 | {TITLE} |" in readme().splitlines()
    assert "selected verified code through Day 90 of a 90-day" in intro


def test_each_readme_command_is_a_guide_command_of_the_installed_script():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    found = commands(section(), [COMMAND])
    documented = commands((ROOT / GUIDE).read_text(encoding="utf-8"), MODULE)

    assert scripts["project"]["scripts"][COMMAND] == (
        f"{platform_release_cli.__name__}:main"
    )
    assert [words[0] for words in found] == ["gates", "audit", "verify", "demo"]
    assert found == documented
    for words in found:
        parsed = platform_release_cli.build_parser().parse_args(words)
        if getattr(parsed, "config", None) is not None:
            assert (ROOT / parsed.config).is_file()
        for name in ("output", "report", "find_links"):
            value = getattr(parsed, name, None)
            assert value is None or str(value).startswith("/tmp/"), value


def test_each_readme_figure_states_its_guide_value():
    text = flat(section())
    found = guide()

    for statement, *sources in (*FIGURES, *BOUNDARY):
        assert statement in text, statement
        for source in sources:
            assert source in found, source
    definition = load_definition(DONE)
    assert definition.condition(4).status == "not-met"
    assert definition.condition(5).status == "not-met"


def test_the_section_names_the_exit_codes_and_both_ci_jobs():
    text = flat(section())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert (platform_release_cli.EXIT_OK, platform_release_cli.EXIT_REJECTED) == (
        0,
        1,
    )
    assert platform_release_cli.EXIT_INVALID == 2
    assert platform_release_cli.EXIT_UNAVAILABLE == 3
    assert platform_release_cli.EXIT_INTERRUPTED == 130
    for words in (
        "The platform commands exit 0 on success. They exit 1 when an evidence "
        "item is missing, or an audit step, a demo component or a check failed.",
        "They exit 3 when the command did not run, for example when git is not on "
        "`PATH`.",
        "All commands exit 130 after a SIGINT.",
        "CI job `platform-release-contracts` runs the release tests on Linux with "
        "NumPy and CPU-only torch, and it fails when a test skips.",
        "The job does not run `audit`.",
        "CI job `retro-contracts` fetches the full history",
    ):
        assert words in text, words
    for job in ("platform-release-contracts", "retro-contracts"):
        assert workflow.count(f"\n  {job}:\n") == 1, job
    assert "happened yet" not in text and "passed in CI" not in text
    links = re.findall(r"\]\((docs/[^)]+)\)", section())
    assert links == [GUIDE, RETRO_GUIDE]
    for link in links:
        assert (ROOT / link).is_file(), link


def test_the_progress_row_keeps_the_personal_work_and_the_gpu_gaps_pending():
    progress = (ROOT / "PROGRESS.md").read_text(encoding="utf-8")
    rows = [line for line in progress.splitlines() if re.match(r"\| (8|9)\d \| ", line)]
    days = [row.split("|")[1].strip() for row in rows]
    (row,) = [row for row in rows if row.startswith("| 90 | ")]
    cells = [cell.strip() for cell in row.strip("|").split("|")]

    updated = progress.splitlines()[2]
    assert updated.startswith("Last updated: ")
    assert updated.removeprefix("Last updated: ") >= "2026-12-08"
    assert days[days.index("90") - 1] == "89"
    assert len(cells) == 4
    assert "definition-of-done check of the ten conditions of Project 3" in cells[1]
    assert "runs 22 component steps" in cells[1]
    assert "Then the audit runs the 22 component steps of" in guide()
    assert "with all 29 steps passed on one macOS host" in cells[1]
    assert cells[1].endswith("No vLLM, SGLang, CUDA or NVIDIA GPU result present.")
    assert cells[2].endswith("pending user confirmation")
    assert cells[3].startswith(
        "A personal retrospective pending. A CV and LinkedIn update pending. Job "
        "applications pending."
    )
    for sentence in cells[3].split(". "):
        assert sentence.rstrip(".").endswith("pending"), sentence
