"""The Linux CI job of the Day 90 retrospective ledger.

The job ``retro-contracts`` checks out the full history, because the ledger
reads the git objects of the pinned commit and its whole first-parent chain.
It installs NumPy without torch, matplotlib or triton, and it requires that
they are absent. It runs the ledger tests and fails when a test skips. Then
the installed ``ledger`` builds the report of the pinned config, and the job
requires some of its exact lines and its pinned seal. The installed
``verify`` must print the same facts and the same seal. On a clone of depth
1, the installed ``ledger`` must exit 3 and write no report. Every file of
the job goes to its evidence folder or to the shallow clone.
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from ai_journey import retro_cli
from test_matmul_roofline_ci_contract import ci_job
from test_retro_package import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
JOB = "retro-contracts"
# The Day 90 platform release job comes right before this job.
PREVIOUS = "platform-release-contracts"
# The latency tails job comes right after this job.
NEXT = "latency-tails-contracts"
SOURCES = "src/ai_journey/retro_*.py"
TESTS = "tests/test_retro_*.py"
EVIDENCE = "$RUNNER_TEMP/retro-evidence/"
SHALLOW = "$RUNNER_TEMP/retro-shallow"
WORKSPACE = "$GITHUB_WORKSPACE/"
PINNED = ROOT / "config/day-90-retrospective.json"
COMMAND = "ai-journey-retro"
GUIDE = ROOT / "docs/retrospective-90-days.md"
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


def installed(command, redirect=">"):
    """Each installed ``command`` line as its arguments and its redirect target."""

    found = []
    for words in command_lines([COMMAND, command]):
        if redirect in words:
            index = words.index(redirect)
            found.append((words[1:index], words[index + 1 :]))
    return found


def required(target):
    """Each exact line that the job greps in ``target``."""

    found = []
    for words in command_lines(["grep", "-Fx"]):
        assert len(words) == 4, words
        if words[3] == target:
            found.append(words[2])
    return found


def local(word, evidence, shallow=None):
    """Map a runner path of the job to this checkout or to a test directory."""

    if word.startswith(WORKSPACE):
        return str(ROOT / word.removeprefix(WORKSPACE))
    if word.startswith(EVIDENCE):
        return str(evidence / word.removeprefix(EVIDENCE))
    if shallow is not None and word.startswith(SHALLOW + "/"):
        return str(shallow / word.removeprefix(SHALLOW + "/"))
    return word


def without_libraries(arguments, evidence, shallow=None):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            WITHOUT,
            ",".join(BLOCKED),
            retro_cli.__name__,
            *[local(word, evidence, shallow) for word in arguments],
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def git(*argv):
    return subprocess.run(
        ["git", *argv],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={key: value for key, value in os.environ.items() if key != "GIT_DIR"},
    )


def test_the_retro_job_follows_the_platform_release_job():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    jobs = re.findall(
        r"^  ([a-z0-9-]+):$", workflow.split("\njobs:\n", 1)[1], flags=re.MULTILINE
    )

    assert jobs.count(JOB) == 1
    assert jobs[jobs.index(JOB) - 1] == PREVIOUS
    assert jobs[jobs.index(JOB) + 1] == NEXT


def test_ci_gates_the_ledger_with_the_full_history_numpy_only_and_no_skip():
    job = ci_job(JOB)

    assert "timeout-minutes: 15" in job
    assert 'python-version: "3.11"' in job
    assert "uses: actions/checkout@v4\n        with:\n          fetch-depth: 0\n" in job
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
        'test "$(git rev-parse --is-shallow-repository)" = false',
        f'python -m pytest -q -rs --junitxml="{EVIDENCE}pytest.xml" {TESTS}',
        'assert suite.get("skipped") == "0", suite.attrib',
        "python -m build --wheel",
        "--no-deps --target",
        "working-directory: ${{ runner.temp }}",
        "ai_journey.__file__.startswith",
        "if: always()",
        "name: retro-contracts-evidence",
    ):
        assert command in job, command
    assert Path(__file__).resolve() in set(ROOT.glob(TESTS))
    assert {path.name for path in ROOT.glob(TESTS)} >= {
        "test_retro_git.py",
        "test_retro_verify.py",
        "test_retro_package.py",
    }


def test_the_installed_ledger_and_verify_print_the_lines_that_the_job_requires(
    tmp_path,
):
    ((build, built_to),) = installed("ledger")
    ((check, checked_to),) = installed("verify")
    ledger = retro_cli.build_parser().parse_args(build)
    verify = retro_cli.build_parser().parse_args(check)

    assert str(ledger.config) == str(verify.config)
    assert str(ledger.config) == WORKSPACE + "config/day-90-retrospective.json"
    assert Path(local(str(ledger.config), tmp_path)) == PINNED
    assert str(ledger.output) == str(verify.report) == EVIDENCE + "retro-ledger.json"
    assert built_to == [EVIDENCE + "ledger.txt"]
    assert checked_to == [EVIDENCE + "verify.txt"]
    built = without_libraries(build, tmp_path)
    checked = without_libraries(check, tmp_path)

    assert built.returncode == retro_cli.EXIT_OK, built.stderr
    assert checked.returncode == retro_cli.EXIT_OK, checked.stderr
    facts = built.stdout.splitlines()
    wanted = required(built_to[0])
    assert len(wanted) == 6
    for line in wanted:
        assert line in facts, line
    assert wanted[-1] == facts[-1] == f"retro_ledger={PINNED_SHA256}"
    assert required(checked_to[0]) == [f"retro_verified={PINNED_SHA256}"]
    # The job compares the facts of both commands without their last lines.
    assert checked.stdout.splitlines() == [
        *facts[:-1],
        f"retro_verified={PINNED_SHA256}",
    ]
    assert f'cmp "{EVIDENCE}ledger-facts.txt" "{EVIDENCE}verify-facts.txt"' in lines()


def test_the_installed_ledger_stops_on_a_clone_of_depth_1(tmp_path):
    shallow = tmp_path / "retro-shallow"
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    steps = [line for line in lines() if line.startswith("git ")]

    assert steps == [
        f'git init -q "{SHALLOW}"',
        f'git -C "{SHALLOW}" fetch -q --depth 1 "file://$GITHUB_WORKSPACE" HEAD',
        f'git -C "{SHALLOW}" checkout -q FETCH_HEAD',
    ]
    assert git("init", "-q", str(shallow)).returncode == 0
    fetched = git(
        "-C", str(shallow), "fetch", "-q", "--depth", "1", ROOT.as_uri(), "HEAD"
    )
    assert fetched.returncode == 0, fetched.stderr
    assert git("-C", str(shallow), "checkout", "-q", "FETCH_HEAD").returncode == 0
    is_shallow = git("-C", str(shallow), "rev-parse", "--is-shallow-repository")
    assert is_shallow.stdout.strip() == "true"

    ((arguments, rest),) = installed("ledger", "2>")
    run = retro_cli.build_parser().parse_args(arguments)
    assert str(run.config) == SHALLOW + "/config/day-90-retrospective.json"
    assert str(run.output) == EVIDENCE + "shallow-ledger.json"
    assert rest == [EVIDENCE + "shallow-unavailable.txt", "||", "status=$?"]
    assert 'test "$status" -eq 3' in lines()
    assert f'test ! -e "{run.output}"' in lines()

    stopped = without_libraries(arguments, evidence, shallow)

    assert stopped.returncode == retro_cli.EXIT_UNAVAILABLE, stopped.stderr
    assert stopped.stdout == ""
    assert stopped.stderr.splitlines() == required(rest[0])
    assert "fetch-depth: 0" in stopped.stderr
    assert not (evidence / "shallow-ledger.json").exists()


def test_each_file_of_the_job_goes_to_its_evidence_folder():
    for line in lines():
        words = shlex.split(line) if line.startswith(("ai-journey-", "python")) else []
        for flag in (">", "2>", "--output"):
            if flag in words:
                assert words[words.index(flag) + 1].startswith(EVIDENCE), line


def test_the_guide_names_the_job():
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert workflow.count(f"\n  {JOB}:\n") == 1
    assert f"The CI job `{JOB}` checks out the full history." in text
    assert (
        "On a clone of depth 1, the installed `ledger` must exit 3 and write no "
        "report."
    ) in text
