"""The Linux CI job of the Day 89 radix cache scheduling lab.

The job ``radix-cache-contracts`` installs NumPy without torch, matplotlib
or triton, and it requires that they are absent. It runs the radix cache
tests and fails when a test skips. Then the installed ``simulate``,
``compare`` and ``schedule`` commands run. The job requires some of their
exact lines and the pinned seal of the report that ``schedule --output``
builds. The installed ``verify`` then checks that report against the pinned
config. Every file of the job goes to its evidence folder.
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from ai_journey import radix_cache_cli
from test_matmul_roofline_ci_contract import ci_job
from test_radix_cache_package import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
JOB = "radix-cache-contracts"
# The Day 88 speculative decoding theory job comes right before this job.
PREVIOUS = "spec-theory-contracts"
# The Day 89 radix prefix reuse job comes right after this job.
NEXT = "radix-serve-contracts"
SOURCES = "src/ai_journey/radix_cache_*.py"
TESTS = "tests/test_radix_cache_*.py"
EVIDENCE = "$RUNNER_TEMP/radix-cache-evidence/"
WORKSPACE = "$GITHUB_WORKSPACE/"
PINNED = ROOT / "config/day-89-radix-cache.json"
COMMAND = "ai-journey-radix-cache"
# The job installs no torch, matplotlib or triton, so this host blocks them.
BLOCKED = ("torch", "matplotlib", "triton")
WITHOUT = """
import importlib
import sys
for name in sys.argv[1].split(","):
    sys.modules[name] = None
sys.exit(importlib.import_module(sys.argv[2]).main(sys.argv[3:]))
"""


def lines():
    return [line.strip() for line in ci_job(JOB).splitlines()]


def command_lines(start):
    """Each job line that begins with the words ``start``, split as a shell does."""

    return [
        shlex.split(line)
        for line in lines()
        if line.startswith(f"{start[0]} ") and shlex.split(line)[: len(start)] == start
    ]


def installed(command):
    """The installed ``command`` line as its arguments and its stdout file."""

    (words,) = command_lines([COMMAND, command])
    if command == "verify":
        return words[1:], None
    redirect = words.index(">")
    assert len(words) == redirect + 2
    return words[1:redirect], words[redirect + 1]


def required(target):
    """Each exact line that the job greps in ``target``."""

    found = []
    for words in command_lines(["grep", "-Fx"]):
        assert len(words) == 4, words
        if words[3] == target:
            found.append(words[2])
    return found


def local(word, evidence):
    """Map a runner path of the job to this checkout or to a test directory."""

    if word.startswith(WORKSPACE):
        return str(ROOT / word.removeprefix(WORKSPACE))
    if word.startswith(EVIDENCE):
        return str(evidence / word.removeprefix(EVIDENCE))
    return word


def without_libraries(arguments, evidence):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            WITHOUT,
            ",".join(BLOCKED),
            radix_cache_cli.__name__,
            *[local(word, evidence) for word in arguments],
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_the_radix_cache_job_follows_the_spec_theory_job():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    jobs = re.findall(
        r"^  ([a-z0-9-]+):$", workflow.split("\njobs:\n", 1)[1], flags=re.MULTILINE
    )

    assert jobs.count(JOB) == 1
    assert jobs[jobs.index(JOB) - 1] == PREVIOUS
    assert jobs[jobs.index(JOB) + 1] == NEXT


def test_ci_gates_the_radix_cache_lab_with_numpy_only_and_no_skip():
    job = ci_job(JOB)

    assert "timeout-minutes: 15" in job
    assert 'python-version: "3.11"' in job
    installs = [line for line in lines() if "pip install" in line]
    assert installs[:3] == [
        'python -m pip install "numpy>=1.24,<2"',
        "python -m pip install -e . --no-deps",
        "python -m pip install ruff==0.6.9 pytest==9.0.2 build==1.2.2.post1",
    ]
    for name in BLOCKED:
        assert not [line for line in installs if name in line], name
    for command in (
        f"ruff check {SOURCES} {TESTS}",
        f"ruff format --check {SOURCES} {TESTS}",
        f"python -m compileall -q {SOURCES} {TESTS}",
        'found = [name for name in ("torch", "matplotlib", "triton") '
        "if importlib.util.find_spec(name) is not None]; assert not found, found",
        f'python -m pytest -q -rs --junitxml="{EVIDENCE}pytest.xml" {TESTS}',
        'assert suite.get("skipped") == "0", suite.attrib',
        "python -m build --wheel",
        "--no-deps --target",
        "working-directory: ${{ runner.temp }}",
        "ai_journey.__file__.startswith",
        "if: always()",
        "name: radix-cache-contracts-evidence",
    ):
        assert command in job, command
    assert Path(__file__).resolve() in set(ROOT.glob(TESTS))
    assert {path.name for path in ROOT.glob(TESTS)} >= {
        "test_radix_cache_verify.py",
        "test_radix_cache_cli.py",
        "test_radix_cache_package.py",
    }


def test_each_installed_command_prints_the_lines_that_the_job_requires(tmp_path):
    outputs = {}
    for command in ("simulate", "compare", "schedule"):
        arguments, stdout = installed(command)
        run = radix_cache_cli.build_parser().parse_args(arguments)
        assert run.command == command
        if command == "simulate":
            assert arguments == ["simulate"]
        else:
            assert str(run.config) == WORKSPACE + "config/day-89-radix-cache.json"
            assert Path(local(str(run.config), tmp_path)) == PINNED
        assert stdout == f"{EVIDENCE}{command}.txt"
        ran = without_libraries(arguments, tmp_path)
        assert ran.returncode == radix_cache_cli.EXIT_OK, ran.stderr
        outputs[stdout] = ran.stdout.splitlines()

    for stdout, printed in outputs.items():
        wanted = required(stdout)
        assert wanted, stdout
        for line in wanted:
            assert line in printed, line
    schedule = required(f"{EVIDENCE}schedule.txt")
    (sealed,) = [line for line in schedule if "_report=" in line]
    assert sealed.startswith(f"radix_cache_report={PINNED_SHA256} ")
    assert radix_cache_cli.TIME_BOUNDARY in schedule
    assert radix_cache_cli.BOUNDARY in required(f"{EVIDENCE}compare.txt")
    # The host line has the load averages of the runner, so no grep names it.
    for line in lines():
        if line.startswith("grep "):
            assert "host machine=" not in line and "load_1m" not in line, line


def test_the_installed_verify_accepts_the_report_of_the_pinned_config(tmp_path):
    build, _ = installed("schedule")
    arguments, _ = installed("verify")
    built = radix_cache_cli.build_parser().parse_args(build)
    verify = radix_cache_cli.build_parser().parse_args(arguments)

    assert str(built.output) == str(verify.report) == EVIDENCE + "radix-cache.json"
    assert str(verify.config) == str(built.config)
    assert without_libraries(build, tmp_path).returncode == radix_cache_cli.EXIT_OK
    checked = without_libraries(arguments, tmp_path)

    assert checked.returncode == radix_cache_cli.EXIT_OK, checked.stderr
    assert checked.stdout.startswith(f"verified_radix_cache={PINNED_SHA256} ")
    # Each file that the job writes goes to its evidence folder.
    for line in lines():
        words = shlex.split(line) if line.startswith(("ai-journey-", "python")) else []
        for flag in (">", "--output"):
            if flag in words:
                assert words[words.index(flag) + 1].startswith(EVIDENCE), line
