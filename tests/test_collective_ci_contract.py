"""The Linux CI job of the Day 83 collective model lab.

The job ``collective-model-contracts`` installs NumPy and the package with no
dependencies, so torch, matplotlib and triton are absent. It runs the lab
tests and fails on a skipped test. Then the installed command simulates two
schedules, builds the sealed report of the pinned config and verifies it.
Each line that the job greps must be a line that the command prints on a
Linux host without torch.
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from ai_journey import collective_cli
from test_collective_package import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
JOB = "collective-model-contracts"
# The Day 82 Metal job was the last job before this one was appended.
PREVIOUS = "metal-tc-contracts"
SOURCES = "src/ai_journey/collective_*.py"
TESTS = "tests/test_collective_*.py"
EVIDENCE = "$RUNNER_TEMP/collective-evidence/"
WORKSPACE = "$GITHUB_WORKSPACE/"
PINNED = "config/day-83-collective-model.json"
COMMAND = "ai-journey-collective"
GUIDE = ROOT / "docs/collective-allreduce-lab.md"
# The runner has no torch, matplotlib or triton, so each name is blocked
# here. The lab never reads the platform name; it answers Linux all the same.
ON_LINUX_WITHOUT_TORCH = """
import importlib
import platform
import sys
for name in ("torch", "matplotlib", "triton"):
    sys.modules[name] = None
platform.system = lambda: "Linux"
sys.exit(importlib.import_module(sys.argv[1]).main(sys.argv[2:]))
"""
# Each installed command of the job: its arguments and its stdout file.
COMMANDS = [
    (
        ["simulate", "--algorithm", "ring", "--ranks", "4", "--elements", "10"],
        EVIDENCE + "simulate-ring.txt",
    ),
    (
        ["simulate", "--algorithm", "double_tree", "--ranks", "13", "--elements", "97"],
        EVIDENCE + "simulate-double-tree.txt",
    ),
    (
        [
            "model",
            "--config",
            WORKSPACE + PINNED,
            "--output",
            EVIDENCE + "collective-model.json",
        ],
        EVIDENCE + "model.txt",
    ),
    (
        [
            "verify",
            "--report",
            EVIDENCE + "collective-model.json",
            "--config",
            WORKSPACE + PINNED,
        ],
        None,
    ),
]


def ci_job(name):
    """The text of one job of the workflow, up to the next job.

    The job runs without torch, so this module reads the workflow itself and
    imports no helper of an earlier lab.
    """

    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = workflow.split(f"\n  {name}:\n", 1)[1]
    following = re.search(r"^  \S", job, flags=re.MULTILINE)
    return job if following is None else job[: following.start()]


def lines():
    return [line.strip() for line in ci_job(JOB).splitlines()]


def installed():
    """Each installed command line as its arguments and its stdout file."""

    found = []
    for line in lines():
        if not line.startswith(f"{COMMAND} "):
            continue
        words = shlex.split(line)
        if ">" in words:
            redirect = words.index(">")
            assert len(words) == redirect + 2, line
            found.append((words[1:redirect], words[redirect + 1]))
        else:
            found.append((words[1:], None))
    return found


def greps(target):
    """The exact lines that the job requires in the file ``target``."""

    found = []
    for line in lines():
        if line.startswith("grep -Fx "):
            words = shlex.split(line)
            assert len(words) == 4, line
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


def on_linux(argv):
    return subprocess.run(
        [sys.executable, "-c", ON_LINUX_WITHOUT_TORCH, collective_cli.__name__, *argv],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_the_collective_job_follows_the_metal_tc_job():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    jobs = re.findall(
        r"^  ([a-z0-9-]+):$", workflow.split("\njobs:\n", 1)[1], flags=re.MULTILINE
    )

    assert jobs.count(JOB) == 1
    assert jobs[jobs.index(JOB) - 1] == PREVIOUS


def test_ci_gates_the_collective_lab_with_numpy_and_without_torch():
    job = ci_job(JOB)

    assert 'python-version: "3.11"' in job
    installs = [line for line in lines() if "pip install" in line]
    assert installs[:3] == [
        'python -m pip install "numpy>=1.24,<2"',
        "python -m pip install -e . --no-deps",
        "python -m pip install ruff==0.6.9 pytest==9.0.2 build==1.2.2.post1",
    ]
    for name in ("torch", "matplotlib", "triton"):
        assert not [line for line in installs if name in line], name
    for command in (
        f"ruff check {SOURCES} {TESTS}",
        f"ruff format --check {SOURCES} {TESTS}",
        f"python -m compileall -q {SOURCES} {TESTS}",
        'for name in ("torch", "matplotlib", "triton") if importlib.util.find_spec('
        "name) is not None]; assert not found, found",
        f'python -m pytest -q -rs --junitxml="{EVIDENCE}pytest.xml" {TESTS}',
        'assert suite.get("skipped") == "0", suite.attrib',
        "python -m build --wheel",
        "--no-deps --target",
        "working-directory: ${{ runner.temp }}",
        "ai_journey.__file__.startswith",
        "name: collective-model-contracts-evidence",
    ):
        assert command in job, command
    assert Path(__file__).resolve() in set(ROOT.glob(TESTS))
    guide = " ".join(GUIDE.read_text(encoding="utf-8").split())
    assert f"The CI job `{JOB}` runs the tests with NumPy and without torch," in guide


def test_ci_runs_each_installed_command_on_the_pinned_config():
    found = installed()
    parsed = [collective_cli.build_parser().parse_args(argv) for argv, _ in found]
    simulate_ring, simulate_tree, model, verify = parsed

    assert found == COMMANDS
    assert (simulate_ring.algorithm, simulate_tree.algorithm) == ("ring", "double_tree")
    assert model.config == verify.config == Path(WORKSPACE + PINNED)
    assert verify.report == model.output
    # The job reads the config from the checkout and writes only to its
    # evidence folder.
    assert str(model.output).startswith(EVIDENCE)
    assert all(target.startswith(EVIDENCE) for _, target in found if target)
    assert len(greps(EVIDENCE + "simulate-ring.txt")) == 2
    assert len(greps(EVIDENCE + "simulate-double-tree.txt")) == 2
    assert greps(EVIDENCE + "model.txt")[-1].startswith(
        f"collective_report={PINNED_SHA256} "
    )


def test_each_ci_grep_line_is_printed_on_a_linux_host_without_torch(tmp_path):
    for argv, target in installed():
        completed = on_linux([local(word, tmp_path) for word in argv])

        assert completed.returncode == collective_cli.EXIT_OK, completed.stderr
        if target is None:
            assert completed.stdout.startswith(f"verified_collective={PINNED_SHA256} ")
            continue
        printed = completed.stdout.splitlines()
        for line in greps(target):
            assert line in printed, line
    assert (tmp_path / "collective-model.json").is_file()
