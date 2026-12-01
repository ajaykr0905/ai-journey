"""The Linux CI job that runs the Day 84 DDP gradient bucketing tests.

The lab files match the globs ``src/ai_journey/ddp*.py`` and
``tests/test_ddp*.py`` of the existing job ``distributed-cpu-lab``. That job
installs CPU-only torch and the package, names the loopback interface for
gloo and gives each process one thread. So the tests that start real gloo
ranks run there on a Linux runner, beside the earlier DDP lab tests. The
lint and compile lines of the job cover the lab sources too. The timeout of
the job was raised for the added tests.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOB = "distributed-cpu-lab"
SOURCES = "src/ai_journey/ddp_bucket_*.py"
TESTS = "tests/test_ddp_bucket_*.py"
TIMEOUT_MINUTES = 25


def ci_job(name):
    """The text of one job of the workflow, up to the next job."""

    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = workflow.split(f"\n  {name}:\n", 1)[1]
    following = re.search(r"^  \S", job, flags=re.MULTILINE)
    return job if following is None else job[: following.start()]


def lines():
    return [line.strip() for line in ci_job(JOB).splitlines()]


def test_the_distributed_job_lints_compiles_and_runs_every_lab_file():
    found = lines()
    lab = set(ROOT.glob(SOURCES)) | set(ROOT.glob(TESTS))

    for command in (
        "ruff check src/ai_journey/ddp*.py tests/test_ddp*.py",
        "ruff format --check src/ai_journey/ddp*.py tests/test_ddp*.py",
        "python -m compileall -q src tests",
        "python -m pytest -q tests/test_ddp*.py",
    ):
        assert found.count(command) == 1, command
    assert len(list(ROOT.glob(SOURCES))) == 15
    assert Path(__file__).resolve() in set(ROOT.glob(TESTS))
    assert lab <= set(ROOT.glob("src/ai_journey/ddp*.py")) | set(
        ROOT.glob("tests/test_ddp*.py")
    )


def test_the_distributed_job_installs_cpu_torch_and_names_the_loopback():
    job = ci_job(JOB)
    installs = [line for line in lines() if "pip install" in line]

    assert 'python-version: "3.11"' in job
    assert installs == [
        "python -m pip install torch --index-url https://download.pytorch.org/whl/cpu",
        "python -m pip install -e . ruff==0.6.9 pytest==9.0.2",
    ]
    environment = job.split("\n    env:\n", 1)[1].split("\n    steps:\n", 1)[0]
    for setting in (
        'OMP_NUM_THREADS: "1"',
        'MKL_NUM_THREADS: "1"',
        "GLOO_SOCKET_IFNAME: lo",
    ):
        assert f"      {setting}\n" in environment + "\n", setting


def test_the_distributed_job_timeout_leaves_room_for_the_lab_tests():
    (minutes,) = re.findall(
        r"^    timeout-minutes: (\d+)$", ci_job(JOB), flags=re.MULTILINE
    )

    assert int(minutes) == TIMEOUT_MINUTES
