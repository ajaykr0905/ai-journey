"""The Linux CI job of the Day 83 gloo all-reduce lab.

The job ``gloo-allreduce-contracts`` installs CPU-only torch, so the tests
that start real gloo ranks run on a Linux runner, and the job fails on a
skipped test. Then the installed ``run`` starts one tiny world of 2 ranks
with 3 sizes. That run checks correctness only: the job requires its counts
and zero mismatches, and it requires no time. The installed ``verify`` binds
that report to its config, and it checks the recorded report of the tests.
Every file of the job goes to its evidence folder, not to the checkout.
"""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from ai_journey import gloo_cli
from ai_journey.gloo_config import load_config
from ai_journey.gloo_launch import LOOPBACK_NAMES
from ai_journey.gloo_report import MEASUREMENT_SCOPE
from test_gloo_launch import requires_gloo
from test_gloo_recorded import RECORDED_REPORT_JSON, RECORDED_SHA256, recorded_config
from test_gloo_report import small_mapping
from test_matmul_roofline_ci_contract import ci_job

ROOT = Path(__file__).resolve().parents[1]
JOB = "gloo-allreduce-contracts"
# The Day 83 collective model job comes right before this job.
PREVIOUS = "collective-model-contracts"
SOURCES = "src/ai_journey/gloo_*.py"
TESTS = "tests/test_gloo_*.py"
EVIDENCE = "$RUNNER_TEMP/gloo-evidence/"
WORKSPACE = "$GITHUB_WORKSPACE/"
PINNED = ROOT / "config/day-83-gloo-allreduce.json"
COMMAND = "ai-journey-gloo"
GUIDE = ROOT / "docs/gloo-allreduce-lab.md"
TINY_NAME = "day-83-gloo-ci-correctness"
TINY = {
    **small_mapping(world_sizes=(2,), max_bytes=16384, iterations=3),
    "name": TINY_NAME,
}
# Each file that a job line writes from a test module: the module, the name
# it imports, the file in the evidence folder and the exact text.
WRITTEN = {
    ("test_gloo_report", "small_mapping"): (
        "tiny-config.json",
        json.dumps(TINY) + "\n",
    ),
    ("test_gloo_recorded", "RECORDED_REPORT_JSON"): (
        "recorded-gloo.json",
        RECORDED_REPORT_JSON + "\n",
    ),
    ("test_gloo_recorded", "recorded_config"): (
        "recorded-gloo-config.json",
        json.dumps(recorded_config().to_mapping()) + "\n",
    ),
}
# torch imports with the real platform name. Then this host gives the
# platform name of the Linux runner, and the job code runs.
WRITE_AFTER_TORCH = """
import platform
import sys
import torch
platform.system = lambda: "Linux"
for code, target in zip(sys.argv[1::2], sys.argv[2::2]):
    sys.argv = ["-c", target]
    exec(compile(code, "-c", "exec"), {"__name__": "__main__"})
"""
RUN_AFTER_TORCH = """
import importlib
import platform
import sys
import torch
platform.system = lambda: "Linux"
sys.exit(importlib.import_module(sys.argv[1]).main(sys.argv[2:]))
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


def writers():
    """Map (module, name) of each ``python -c`` writer to its code and target."""

    found = {}
    for words in command_lines(["python", "-c"]):
        source = re.search(r"from (test_\w+) import (\w+);", words[2])
        if source is not None:
            assert source.groups() not in found, source.groups()
            found[source.groups()] = (words[2], words[3])
    return found


def installed_run():
    """The tiny run line as its parser arguments and its stdout file."""

    (words,) = command_lines([COMMAND, "run"])
    redirect = words.index(">")
    assert len(words) == redirect + 2
    return words[1:redirect], words[redirect + 1]


def required_pattern():
    """The pattern that the job greps in the stdout of the tiny run."""

    (words,) = command_lines(["grep", "-E"])
    _, run_output = installed_run()
    assert words[3:] == [run_output]
    return words[2]


def local(word, evidence):
    """Map a runner path of the job to this checkout or to a test directory."""

    if word.startswith(WORKSPACE):
        return str(ROOT / word.removeprefix(WORKSPACE))
    if word.startswith(EVIDENCE):
        return str(evidence / word.removeprefix(EVIDENCE))
    return word


def write(keys, evidence):
    """Run the job writers of ``keys`` as on the runner, into ``evidence``."""

    found = writers()
    arguments = []
    for key in keys:
        code, target = found[key]
        arguments += [code, local(target, evidence)]
    completed = subprocess.run(
        [sys.executable, "-c", WRITE_AFTER_TORCH, *arguments],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={
            **os.environ,
            "GITHUB_WORKSPACE": str(ROOT),
            "PYTHONPATH": str(ROOT / "src"),
        },
    )
    assert completed.returncode == 0, completed.stderr


def test_the_gloo_job_follows_the_collective_job():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    jobs = re.findall(
        r"^  ([a-z0-9-]+):$", workflow.split("\njobs:\n", 1)[1], flags=re.MULTILINE
    )

    assert jobs.count(JOB) == 1
    # The Day 83 gloo job was appended after the collective job. Later jobs
    # follow it.
    assert jobs[jobs.index(JOB) - 1] == PREVIOUS


def test_ci_gates_the_gloo_lab_with_cpu_only_torch_and_no_skip():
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
        "assert dist.is_available() and dist.is_gloo_available(); "
        "assert not torch.cuda.is_available()",
        f'python -m pytest -q -rs --junitxml="{EVIDENCE}pytest.xml" {TESTS}',
        'assert suite.get("skipped") == "0", suite.attrib',
        "python -m build --wheel",
        "--no-deps --target",
        "working-directory: ${{ runner.temp }}",
        "ai_journey.__file__.startswith",
        "name: gloo-allreduce-contracts-evidence",
    ):
        assert command in job, command
    assert Path(__file__).resolve() in set(ROOT.glob(TESTS))
    guide = " ".join(GUIDE.read_text(encoding="utf-8").split())
    assert (
        f"The CI job `{JOB}` runs the tests on a Linux runner with CPU-only torch, "
        "and it fails when a test skips."
    ) in guide


def test_ci_runs_one_tiny_two_rank_world_for_correctness_only(tmp_path):
    arguments, stdout = installed_run()
    run = gloo_cli.build_parser().parse_args(arguments)
    (verify,) = (
        gloo_cli.build_parser().parse_args(words[1:])
        for words in command_lines([COMMAND, "verify"])
        if "tiny-run.json" in words[3]
    )
    found = writers()
    write([("test_gloo_report", "small_mapping")], tmp_path)
    tiny = load_config(tmp_path / "tiny-config.json")
    pinned = load_config(PINNED)
    samples = 2 * len(tiny.benchmark.sizes()) * tiny.benchmark.iterations
    checked = (
        2
        * len(tiny.benchmark.sizes())
        * (tiny.benchmark.warmup + tiny.benchmark.iterations)
    )

    assert {key: target for key, (_, target) in found.items()} == {
        key: EVIDENCE + name for key, (name, _) in WRITTEN.items()
    }
    assert str(run.config) == str(verify.config) == EVIDENCE + "tiny-config.json"
    assert str(run.output) == str(verify.report) == EVIDENCE + "tiny-run.json"
    assert stdout == EVIDENCE + "tiny-run.txt"
    assert tiny.name == TINY_NAME
    assert tiny.launch.world_sizes == (2,)
    assert tiny.benchmark.sizes() == (1024, 4096, 16384)
    assert (tiny.benchmark.warmup, tiny.benchmark.iterations) == (1, 3)
    assert tiny.statement == pinned.statement
    assert tiny.declared == pinned.declared and tiny.sources == pinned.sources
    assert required_pattern() == (
        f"^gloo_allreduce_measurement=[0-9a-f]{{64}} worlds=2 sizes=3 "
        f"timed_samples={samples} checked_results={checked} mismatched_results=0 "
        f"scope={MEASUREMENT_SCOPE} "
    )
    # The job requires counts only. No grep names a time or a rate.
    for line in lines():
        if line.startswith("grep "):
            assert "_us=" not in line and "busbw" not in line and "algbw" not in line
    # Each file that the job writes goes to its evidence folder.
    for line in lines():
        words = shlex.split(line) if line.startswith(("ai-journey-", "python")) else []
        for flag in (">", "--output"):
            if flag in words:
                assert words[words.index(flag) + 1].startswith(EVIDENCE), line


@requires_gloo
def test_the_tiny_ci_run_passes_its_checks_on_this_host(tmp_path):
    arguments, _ = installed_run()
    (verify,) = [
        words
        for words in command_lines([COMMAND, "verify"])
        if "tiny-run.json" in words[3]
    ]
    write([("test_gloo_report", "small_mapping")], tmp_path)
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    ran = subprocess.run(
        [
            sys.executable,
            "-c",
            RUN_AFTER_TORCH,
            gloo_cli.__name__,
            *[local(word, tmp_path) for word in arguments],
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=environment,
    )
    checked = subprocess.run(
        [
            sys.executable,
            "-c",
            RUN_AFTER_TORCH,
            gloo_cli.__name__,
            *[local(word, tmp_path) for word in verify[1:]],
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=environment,
    )

    assert ran.returncode == gloo_cli.EXIT_OK, ran.stderr
    assert re.search(required_pattern(), ran.stdout, flags=re.MULTILINE), ran.stdout
    assert checked.returncode == gloo_cli.EXIT_OK, checked.stderr
    report = json.loads((tmp_path / "tiny-run.json").read_text(encoding="ascii"))
    assert report["measured"] is True
    assert report["environment"]["platform_system"] == "Linux"
    assert report["worlds"][0]["gloo_settings"]["interface"] in LOOPBACK_NAMES


def test_ci_verifies_the_recorded_report_against_its_config(tmp_path, capsys):
    found = writers()
    (recorded,) = [
        words
        for words in command_lines([COMMAND, "verify"])
        if "recorded-gloo.json" in words[3]
    ]
    parsed = gloo_cli.build_parser().parse_args(recorded[1:])

    assert str(parsed.report) == EVIDENCE + "recorded-gloo.json"
    assert str(parsed.config) == EVIDENCE + "recorded-gloo-config.json"
    keys = [key for key in WRITTEN if key[0] == "test_gloo_recorded"]
    write(keys, tmp_path)
    for key in keys:
        name, text = WRITTEN[key]
        assert found[key][1] == EVIDENCE + name
        assert (tmp_path / name).read_text(encoding="ascii") == text
    assert gloo_cli.main([local(word, tmp_path) for word in recorded[1:]]) == 0
    assert capsys.readouterr().out.startswith(
        f"verified_gloo_allreduce_measurement={RECORDED_SHA256} "
    )
