"""The Linux CI job of the Day 90 inference platform release.

The job ``platform-release-contracts`` checks out the full history, because
some tests of the release read it. It installs NumPy and CPU-only torch, so
the demo test with torch runs too. It runs the release tests and fails when
a test skips. Then the installed command checks the gates of the checkout,
verifies the two recorded audit reports and runs the demo. The job never
runs ``audit``: one macOS host ran the recorded audit, and no Linux host ran
it. Every file of the job goes to its evidence folder, not to the checkout.
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from ai_journey import platform_release_cli
from ai_journey.platform_release_demo import BOUNDARY
from ai_journey.platform_release_gates import load_definition
from test_matmul_roofline_ci_contract import ci_job
from test_platform_release_demo import CI_TINY_WORDS, LINES
from test_platform_release_recorded import (
    RECORDED_AUDIT_JSON,
    RECORDED_SHA256,
    SECOND_AUDIT_JSON,
    SECOND_SHA256,
)

ROOT = Path(__file__).resolve().parents[1]
JOB = "platform-release-contracts"
# The Day 89 radix prefix reuse job comes right before this job.
PREVIOUS = "radix-serve-contracts"
# The Day 90 retrospective ledger job comes right after this job.
NEXT = "retro-contracts"
SOURCES = "src/ai_journey/platform_release_*.py"
TESTS = "tests/test_platform_release_*.py"
EVIDENCE = "$RUNNER_TEMP/platform-release-evidence/"
WORKSPACE = "$GITHUB_WORKSPACE/"
COMMAND = "ai-journey-platform"
DONE = ROOT / "config/day-90-definition-of-done.json"
PLAN = ROOT / "config/day-90-platform-release.json"
GUIDE = ROOT / "docs/inference-platform-release.md"
# Each file that a job line writes from a test module: the module, the name
# it imports, the file in the evidence folder and the exact text.
WRITTEN = {
    ("test_platform_release_recorded", "RECORDED_AUDIT_JSON"): (
        "recorded-audit.json",
        RECORDED_AUDIT_JSON + "\n",
    ),
    ("test_platform_release_recorded", "SECOND_AUDIT_JSON"): (
        "second-audit.json",
        SECOND_AUDIT_JSON + "\n",
    ),
}
# The job installs no matplotlib or triton, so this host blocks them.
BLOCKED = ("matplotlib", "triton")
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
    """Each installed ``command`` line as its arguments and its stdout file."""

    found = []
    for words in command_lines([COMMAND, command]):
        redirect = words.index(">")
        assert len(words) == redirect + 2, words
        found.append((words[1:redirect], words[redirect + 1]))
    return found


def required(target, flag="-Fx"):
    """Each pattern that the job greps in ``target`` with ``flag``."""

    found = []
    for words in command_lines(["grep", flag]):
        assert len(words) == 4, words
        if words[3] == target:
            found.append(words[2])
    return found


def local(word, evidence):
    """Map a runner path of the job to this checkout or to a test directory."""

    if word.startswith(WORKSPACE):
        return str(ROOT / word.removeprefix(WORKSPACE))
    if word == WORKSPACE.rstrip("/"):
        return str(ROOT)
    if word.startswith(EVIDENCE):
        return str(evidence / word.removeprefix(EVIDENCE))
    return word


def writers():
    """Map (module, name) of each ``python -c`` writer to its code and target."""

    found = {}
    for words in command_lines(["python", "-c"]):
        source = re.search(r"from (test_\w+) import (\w+);", words[2])
        if source is not None:
            assert source.groups() not in found, source.groups()
            found[source.groups()] = (words[2], words[3])
    return found


def without_libraries(arguments, evidence):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            WITHOUT,
            ",".join(BLOCKED),
            platform_release_cli.__name__,
            *[local(word, evidence) for word in arguments],
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_the_platform_release_job_follows_the_radix_serve_job():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    jobs = re.findall(
        r"^  ([a-z0-9-]+):$", workflow.split("\njobs:\n", 1)[1], flags=re.MULTILINE
    )

    assert jobs.count(JOB) == 1
    assert jobs[jobs.index(JOB) - 1] == PREVIOUS
    assert jobs[jobs.index(JOB) + 1] == NEXT


def test_ci_gates_the_release_with_the_full_history_and_no_skip():
    job = ci_job(JOB)

    assert "timeout-minutes: 20" in job
    assert 'python-version: "3.11"' in job
    assert "uses: actions/checkout@v4\n        with:\n          fetch-depth: 0\n" in job
    installs = [line for line in lines() if "pip install" in line]
    assert installs[:4] == [
        "python -m pip install torch --index-url https://download.pytorch.org/whl/cpu",
        'python -m pip install "numpy>=1.24,<2"',
        "python -m pip install -e . --no-deps",
        "python -m pip install ruff==0.6.9 pytest==9.0.2 build==1.2.2.post1 "
        "setuptools==84.2.1",
    ]
    for name in BLOCKED:
        assert not [line for line in installs if name in line], name
    for command in (
        f"ruff check {SOURCES} {TESTS}",
        f"ruff format --check {SOURCES} {TESTS}",
        f"python -m compileall -q {SOURCES} {TESTS}",
        "assert not torch.cuda.is_available(); "
        "assert not torch.backends.mps.is_available()",
        'test "$(git rev-parse --is-shallow-repository)" = false',
        f'python -m pytest -q -rs --junitxml="{EVIDENCE}pytest.xml" {TESTS}',
        'assert suite.get("skipped") == "0", suite.attrib',
        "python -m build --wheel",
        "--no-deps --target",
        "working-directory: ${{ runner.temp }}",
        "ai_journey.__file__.startswith",
        "if: always()",
        "name: platform-release-contracts-evidence",
    ):
        assert command in job, command
    assert Path(__file__).resolve() in set(ROOT.glob(TESTS))
    assert {path.name for path in ROOT.glob(TESTS)} >= {
        "test_platform_release_recorded.py",
        "test_platform_release_demo.py",
        "test_platform_release_package.py",
    }


def test_the_job_never_runs_the_audit():
    assert command_lines([COMMAND, "audit"]) == []
    for line in lines():
        if line.startswith(COMMAND):
            assert shlex.split(line)[1] in ("gates", "verify", "demo"), line
    assert "No Linux host ran it." in " ".join(GUIDE.read_text("utf-8").split())


def test_the_installed_gates_print_the_lines_that_the_job_requires(tmp_path):
    ((arguments, stdout),) = installed("gates")
    run = platform_release_cli.build_parser().parse_args(arguments)

    assert str(run.config) == WORKSPACE + "config/day-90-definition-of-done.json"
    assert Path(local(str(run.config), tmp_path)) == DONE
    assert str(run.root) == WORKSPACE.rstrip("/")
    assert stdout == f"{EVIDENCE}gates.txt"
    ran = without_libraries(arguments, tmp_path)

    assert ran.returncode == platform_release_cli.EXIT_OK, ran.stderr
    printed = ran.stdout.splitlines()
    wanted = required(stdout)
    assert len(wanted) == 4
    for line in wanted:
        assert line in printed, line
    assert wanted[-1] == printed[-1]
    assert " evidence=61/61 missing=0 holds=true" in wanted[-1]


def test_the_definition_of_done_names_this_job_for_condition_10():
    release = load_definition(DONE).condition(10)

    assert JOB in release.evidence.ci_jobs
    assert release.status == "partly-met"


def test_the_installed_verify_accepts_both_recorded_audits(tmp_path):
    found = writers()

    assert {key: target for key, (_, target) in found.items()} == {
        key: EVIDENCE + name for key, (name, _) in WRITTEN.items()
    }
    arguments = []
    for key in WRITTEN:
        code, target = found[key]
        arguments += [code, local(target, tmp_path)]
    for code, target in zip(arguments[::2], arguments[1::2], strict=True):
        written = subprocess.run(
            [sys.executable, "-c", code, target],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env={
                **os.environ,
                "GITHUB_WORKSPACE": str(ROOT),
                "PYTHONPATH": str(ROOT / "src"),
            },
        )
        assert written.returncode == 0, written.stderr
    for key, (name, text) in WRITTEN.items():
        assert (tmp_path / name).read_text(encoding="ascii") == text, key

    runs = installed("verify")
    assert [stdout for _, stdout in runs] == [
        f"{EVIDENCE}verify-recorded.txt",
        f"{EVIDENCE}verify-second.txt",
    ]
    for (verify, stdout), seal in zip(
        runs, (RECORDED_SHA256, SECOND_SHA256), strict=True
    ):
        parsed = platform_release_cli.build_parser().parse_args(verify)
        assert Path(local(str(parsed.config), tmp_path)) == PLAN
        checked = without_libraries(verify, tmp_path)
        assert checked.returncode == platform_release_cli.EXIT_OK, checked.stderr
        (line,) = required(stdout)
        assert checked.stdout == line + "\n"
        assert line.startswith(f"verified_platform_audit={seal} ")


def test_the_installed_demo_prints_the_lines_that_the_job_requires(tmp_path):
    ((arguments, stdout),) = installed("demo")
    run = platform_release_cli.build_parser().parse_args(arguments)

    assert str(run.output) == f"{EVIDENCE}demo"
    assert str(run.root) == WORKSPACE.rstrip("/")
    assert stdout == f"{EVIDENCE}demo.txt"
    exact = required(stdout)
    patterns = required(stdout, "-E")
    # Each exact line is a line of the demo test, never a time or a count
    # that changes from run to run.
    assert len(exact) == 6
    assert BOUNDARY in exact
    for line in exact:
        assert any(re.fullmatch(pattern, line) for pattern in LINES), line
        for word in ("seconds=", "recovery_ms", "attempts=", "spans="):
            assert word not in line, line
    assert len(patterns) == 2
    assert patterns[0].startswith("^demo radix-serve: radix_serve_measurement=")
    assert patterns[0].endswith(CI_TINY_WORDS)
    assert patterns[1].startswith("^platform_demo passed=true seconds=")

    ran = subprocess.run(
        [
            sys.executable,
            "-m",
            platform_release_cli.__name__,
            *[local(word, tmp_path) for word in arguments],
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )

    assert ran.returncode == platform_release_cli.EXIT_OK, ran.stderr
    printed = ran.stdout.splitlines()
    for line in exact:
        assert line in printed, line
    # This host has torch, as the runner has CPU-only torch.
    for pattern in patterns:
        assert re.search(pattern, ran.stdout, flags=re.MULTILINE), pattern
    # Each file that the job writes goes to its evidence folder.
    for line in lines():
        words = shlex.split(line) if line.startswith(("ai-journey-", "python")) else []
        for flag in (">", "--output"):
            if flag in words:
                assert words[words.index(flag) + 1].startswith(EVIDENCE), line


def test_the_guide_names_the_job():
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert workflow.count(f"\n  {JOB}:\n") == 1
    assert (
        f"The CI job `{JOB}` runs the tests of this release on Linux with NumPy "
        "and CPU-only torch."
    ) in text
    assert "The job does not run `audit`." in text
