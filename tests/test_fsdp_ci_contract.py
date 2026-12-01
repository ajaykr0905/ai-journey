"""The Linux CI job of the Day 84 FSDP sharding and ZeRO memory lab.

The job ``fsdp-model-contracts`` installs CPU-only torch, so the tests that
start real torch FSDP ranks on CPU with gloo run on a Linux runner. The job
fails on a skip that it does not explain: only the two tests that read the
installed torch 2.15.0 files may skip, and only when the runner has another
torch version. Then the installed ``model`` prints the declared memory model
and the installed ``shard`` checks the sharding against torch. The installed
``verify`` checks both reports against the pinned config. Each file of the
job goes to its evidence folder, not to the checkout.
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey import fsdp_cli
from ai_journey.fsdp_config import load_config
from ai_journey.fsdp_probe import torch_unavailable_reason

ROOT = Path(__file__).resolve().parents[1]
JOB = "fsdp-model-contracts"
# The Day 83 gloo job was the last job before this one was appended.
PREVIOUS = "gloo-allreduce-contracts"
SOURCES = "src/ai_journey/fsdp_*.py"
TESTS = "tests/test_fsdp_*.py"
EVIDENCE = "$RUNNER_TEMP/fsdp-evidence/"
WORKSPACE = "$GITHUB_WORKSPACE/"
PINNED = "config/day-84-fsdp-model.json"
COMMAND = "ai-journey-fsdp"
# The only tests that may skip in the job, and the reason that each gives.
EXPLAINED = {
    "test_installed_sources_match_their_pinned_digests",
    "test_each_torch_quote_is_in_its_installed_file",
}
UNAVAILABLE = torch_unavailable_reason()
# torch imports with the real platform name. Then this host gives the
# platform name of the Linux runner, and the job command runs.
RUN_AFTER_TORCH = """
import importlib
import platform
import sys
import torch
platform.system = lambda: "Linux"
sys.exit(importlib.import_module(sys.argv[1]).main(sys.argv[2:]))
"""


def ci_job(name):
    """The text of one job of the workflow, up to the next job."""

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
    """The exact lines and the patterns that the job requires in ``target``."""

    exact, patterns = [], []
    for line in lines():
        if line.startswith("grep "):
            words = shlex.split(line)
            assert len(words) == 4 and words[1] in ("-Fx", "-E"), line
            if words[3] == target:
                (exact if words[1] == "-Fx" else patterns).append(words[2])
    return exact, patterns


def skip_check():
    """The code of the job line that reads the skips of the test results."""

    (words,) = [
        shlex.split(line)
        for line in lines()
        if line.startswith("python -c ") and 'findall("skipped")' in line
    ]
    assert words[3:] == [EVIDENCE + "pytest.xml"]
    return words[2]


def local(word, evidence):
    """Map a runner path of the job to this checkout or to a test directory."""

    if word.startswith(WORKSPACE):
        return str(ROOT / word.removeprefix(WORKSPACE))
    if word.startswith(EVIDENCE):
        return str(evidence / word.removeprefix(EVIDENCE))
    return word


def after_torch(argv):
    return subprocess.run(
        [sys.executable, "-c", RUN_AFTER_TORCH, fsdp_cli.__name__, *argv],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def results(path, skips, count=None):
    """Write a JUnit file with one passed test and the given skips."""

    cases = '<testcase classname="tests.test_fsdp_comm" name="test_passes" />'
    for name, message in skips:
        cases += (
            f'<testcase classname="tests.test_fsdp_config" name="{name}">'
            f'<skipped type="pytest.skip" message="{message}">reason</skipped>'
            "</testcase>"
        )
    total = len(skips) if count is None else count
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests">'
        f'<testsuite name="pytest" errors="0" failures="0" skipped="{total}" '
        f'tests="{len(skips) + 1}">{cases}</testsuite></testsuites>',
        encoding="utf-8",
    )
    return path


def test_the_fsdp_job_follows_the_gloo_job():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    jobs = re.findall(
        r"^  ([a-z0-9-]+):$", workflow.split("\njobs:\n", 1)[1], flags=re.MULTILINE
    )

    assert jobs.count(JOB) == 1
    assert jobs[jobs.index(JOB) - 1] == PREVIOUS


def test_ci_gates_the_fsdp_lab_with_cpu_only_torch():
    job = ci_job(JOB)

    assert 'python-version: "3.11"' in job
    installs = [line for line in lines() if "pip install" in line]
    assert installs[:4] == [
        "python -m pip install torch --index-url https://download.pytorch.org/whl/cpu",
        'python -m pip install "numpy>=1.24,<2"',
        "python -m pip install -e . --no-deps",
        "python -m pip install ruff==0.6.9 pytest==9.0.2 build==1.2.2.post1",
    ]
    assert not [line for line in installs if "matplotlib" in line]
    assert not [line for line in installs if "triton" in line]
    for command in (
        f"ruff check {SOURCES} {TESTS}",
        f"ruff format --check {SOURCES} {TESTS}",
        f"python -m compileall -q {SOURCES} {TESTS}",
        "from torch.distributed.fsdp import FullyShardedDataParallel, fully_shard; "
        "assert dist.is_available() and dist.is_gloo_available(); "
        "assert not torch.cuda.is_available()",
        f'python -m pytest -q -rs --junitxml="{EVIDENCE}pytest.xml" {TESTS}',
        "python -m build --wheel",
        "--no-deps --target",
        "working-directory: ${{ runner.temp }}",
        "ai_journey.__file__.startswith",
        "if: always()",
        "name: fsdp-model-contracts-evidence",
    ):
        assert command in job, command
    assert Path(__file__).resolve() in set(ROOT.glob(TESTS))


def test_the_job_explains_each_skip_that_it_accepts(tmp_path):
    code = skip_check()
    source = (ROOT / "tests/test_fsdp_config.py").read_text(encoding="utf-8")
    other = "torch 2.16.0 is not the pinned 2.15.0"
    cases = {
        "none": ([], None, 0),
        "explained": ([(name, other) for name in sorted(EXPLAINED)], None, 0),
        "no torch": ([(min(EXPLAINED), "torch is not installed, so x")], None, 1),
        "no fsdp": ([("test_real_torch", "FSDP on CPU: no gloo")], None, 1),
        "hidden": ([], 1, 1),
    }

    for name in EXPLAINED:
        assert f"def {name}():" in source, name
    assert 'pytest.skip(f"torch {torch.__version__} is not the pinned 2.15.0")' in (
        source
    )
    assert re.fullmatch(r"torch \S+ is not the pinned 2\.15\.0", other)
    for label, (skips, count, code_expected) in cases.items():
        path = results(tmp_path / f"{label}.xml", skips, count)
        checked = subprocess.run(
            [sys.executable, "-c", code, str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert checked.returncode == code_expected, (label, checked.stderr)


def test_ci_runs_each_installed_command_on_the_pinned_config():
    found = installed()
    parsed = [fsdp_cli.build_parser().parse_args(argv) for argv, _ in found]
    model, verify_model, shard, verify_shard = parsed

    assert [item.command for item in parsed] == ["model", "verify", "shard", "verify"]
    assert {str(item.config) for item in parsed} == {WORKSPACE + PINNED}
    assert str(verify_model.report) == str(model.output)
    assert str(verify_shard.report) == str(shard.output)
    # The job reads the config from the checkout and writes only to its
    # evidence folder.
    for item in (model.output, shard.output):
        assert str(item).startswith(EVIDENCE)
    assert [target for _, target in found] == [
        EVIDENCE + "model.txt",
        None,
        EVIDENCE + "shard.txt",
        None,
    ]
    model_exact, model_patterns = greps(EVIDENCE + "model.txt")
    shard_exact, shard_patterns = greps(EVIDENCE + "shard.txt")
    assert len(model_exact) == 4 and len(model_patterns) == 1
    assert len(shard_exact) == 3 and len(shard_patterns) == 2
    sharding = load_config(ROOT / PINNED).sharding
    assert shard_exact == [
        f"fsdp_check world={world} "
        + " ".join(
            f"{name}={world * len(sharding.cases)}"
            for name in (
                "comparisons",
                "layout_matches",
                "loss_matches",
                "grad_layout_matches",
            )
        )
        for world in sharding.world_sizes
    ]


def test_each_ci_model_line_is_printed_after_torch_imports(tmp_path):
    (model, _), (verify, _) = installed()[:2]
    modeled = after_torch([local(word, tmp_path) for word in model])
    checked = after_torch([local(word, tmp_path) for word in verify])

    assert modeled.returncode == fsdp_cli.EXIT_OK, modeled.stderr
    printed = modeled.stdout.splitlines()
    exact, patterns = greps(EVIDENCE + "model.txt")
    for line in exact:
        assert line in printed, line
    for pattern in patterns:
        assert re.search(pattern, modeled.stdout, flags=re.MULTILINE), pattern
    assert checked.returncode == fsdp_cli.EXIT_OK, checked.stderr
    digest = printed[-1].split()[0].removeprefix("fsdp_model=")
    assert checked.stdout.startswith(f"verified_fsdp_model={digest} ")


@pytest.mark.skipif(UNAVAILABLE is not None, reason=f"FSDP on CPU: {UNAVAILABLE}")
def test_each_ci_shard_line_is_printed_after_torch_imports(tmp_path):
    (shard, _), (verify, _) = installed()[2:]
    sharded = after_torch([local(word, tmp_path) for word in shard])
    checked = after_torch([local(word, tmp_path) for word in verify])

    assert sharded.returncode == fsdp_cli.EXIT_OK, sharded.stderr
    printed = sharded.stdout.splitlines()
    exact, patterns = greps(EVIDENCE + "shard.txt")
    for line in exact:
        assert line in printed, line
    for pattern in patterns:
        assert re.search(pattern, sharded.stdout, flags=re.MULTILINE), pattern
    assert checked.returncode == fsdp_cli.EXIT_OK, checked.stderr
    assert checked.stdout.startswith("verified_fsdp_check=")
    assert (tmp_path / "fsdp-shard.json").is_file()
