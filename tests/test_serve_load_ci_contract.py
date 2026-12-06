"""The Linux CI job of the Day 87 serving load test.

The job ``serve-load-contracts`` installs CPU-only torch, so the tests run on
a Linux runner where MPS is not available. Then the installed ``run`` serves
one tiny mix on the CPU. That run checks correctness only: the job requires
its counts and zero mismatched passes, and it requires no time, rate or
cost. The installed ``verify`` binds that report to its config, and it
checks the recorded report of the tests. Every file of the job goes to its
evidence folder, not to the checkout.
"""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from ai_journey import serve_load_cli
from ai_journey.serve_load_config import load_config
from ai_journey.serve_load_report import MEASUREMENT_SCOPE
from test_matmul_roofline_ci_contract import ci_job
from test_serve_load_config import small_mapping
from test_serve_load_recorded import (
    RECORDED_REPORT_JSON,
    RECORDED_SHA256,
    recorded_config,
)

ROOT = Path(__file__).resolve().parents[1]
JOB = "serve-load-contracts"
# The Day 86 paged attention job comes right before this job.
PREVIOUS = "metal-paged-contracts"
# The Day 88 speculative decoding job was appended right after this job.
NEXT = "spec-decode-contracts"
SOURCES = "src/ai_journey/serve_load_*.py"
TESTS = "tests/test_serve_load_*.py"
EVIDENCE = "$RUNNER_TEMP/serve-load-evidence/"
WORKSPACE = "$GITHUB_WORKSPACE/"
PINNED = ROOT / "config/day-87-serve-load.json"
COMMAND = "ai-journey-serve-load"
GUIDE = ROOT / "docs/serve-load-test-lab.md"
TINY_NAME = "day-87-serve-load-ci-correctness"
TINY = {**small_mapping(), "name": TINY_NAME}
# Each file that a job line writes from a test module: the module, the name
# it imports, the file in the evidence folder and the exact text.
WRITTEN = {
    ("test_serve_load_config", "small_mapping"): (
        "tiny-config.json",
        json.dumps(TINY) + "\n",
    ),
    ("test_serve_load_recorded", "RECORDED_REPORT_JSON"): (
        "recorded-serve-load.json",
        RECORDED_REPORT_JSON + "\n",
    ),
    ("test_serve_load_recorded", "recorded_config"): (
        "recorded-serve-load-config.json",
        json.dumps(recorded_config().to_mapping()) + "\n",
    ),
}
# torch imports with the real platform name. Then this host gives the
# platform name of the Linux runner and reports no MPS, and the job code runs.
WRITE_AFTER_TORCH = """
import platform
import sys
import torch
platform.system = lambda: "Linux"
torch.backends.mps.is_available = lambda: False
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
torch.backends.mps.is_available = lambda: False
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


def test_the_serve_load_job_follows_the_metal_paged_job():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    jobs = re.findall(
        r"^  ([a-z0-9-]+):$", workflow.split("\njobs:\n", 1)[1], flags=re.MULTILINE
    )

    assert jobs.count(JOB) == 1
    assert jobs[jobs.index(JOB) - 1] == PREVIOUS
    assert jobs[jobs.index(JOB) + 1] == NEXT


def test_ci_gates_the_serve_load_lab_with_cpu_only_torch():
    job = ci_job(JOB)

    assert "timeout-minutes: 15" in job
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
        "assert not torch.cuda.is_available(); "
        "assert not torch.backends.mps.is_available()",
        f'python -m pytest -q -rs --junitxml="{EVIDENCE}pytest.xml" {TESTS}',
        "python -m build --wheel",
        "--no-deps --target",
        "working-directory: ${{ runner.temp }}",
        "ai_journey.__file__.startswith",
        "name: serve-load-contracts-evidence",
    ):
        assert command in job, command
    assert Path(__file__).resolve() in set(ROOT.glob(TESTS))
    guide = " ".join(GUIDE.read_text(encoding="utf-8").split())
    assert (
        f"The CI job `{JOB}` runs the tests on a Linux runner with CPU-only torch. "
        "Then the installed `run` serves one tiny mix on the CPU for correctness "
        "only, and the installed `verify` checks that report and the recorded "
        "report."
    ) in guide


def test_ci_runs_one_tiny_cpu_mix_for_correctness_only(tmp_path):
    arguments, stdout = installed_run()
    run = serve_load_cli.build_parser().parse_args(arguments)
    (verify,) = (
        serve_load_cli.build_parser().parse_args(words[1:])
        for words in command_lines([COMMAND, "verify"])
        if "tiny-run.json" in words[3]
    )
    found = writers()
    write([("test_serve_load_config", "small_mapping")], tmp_path)
    tiny = load_config(tmp_path / "tiny-config.json")
    pinned = load_config(PINNED)
    sides = len(tiny.load.batch_sizes)
    timed = sides * tiny.load.repeats
    checked = sides * (tiny.load.warmup + tiny.load.repeats)

    assert {key: target for key, (_, target) in found.items()} == {
        key: EVIDENCE + name for key, (name, _) in WRITTEN.items()
    }
    assert str(run.config) == str(verify.config) == EVIDENCE + "tiny-config.json"
    assert str(run.output) == str(verify.report) == EVIDENCE + "tiny-run.json"
    assert stdout == EVIDENCE + "tiny-run.txt"
    assert run.require_mps is False
    assert tiny.name == TINY_NAME
    assert tiny.load.devices == ("cpu",)
    assert (timed, checked) == (9, 12)
    assert tiny.statement == pinned.statement
    assert tiny.prices == pinned.prices and tiny.sources == pinned.sources
    assert required_pattern() == (
        f"^serve_load_measurement=[0-9a-f]{{64}} devices=cpu skipped=none "
        f"timed_passes={timed} checked_passes={checked} mismatched_passes=0 "
        f"scope={MEASUREMENT_SCOPE} "
    )
    # The job requires counts only. No grep names a time, a rate or a cost.
    for line in lines():
        if line.startswith("grep "):
            for word in ("_ms", "tokens_per_second", "usd", "ttft", "tpot"):
                assert word not in line, line
    # Each file that the job writes goes to its evidence folder.
    for line in lines():
        words = shlex.split(line) if line.startswith(("ai-journey-", "python")) else []
        for flag in (">", "--output"):
            if flag in words:
                assert words[words.index(flag) + 1].startswith(EVIDENCE), line


def test_the_tiny_ci_run_passes_its_checks_on_this_host(tmp_path):
    arguments, _ = installed_run()
    (verify,) = [
        words
        for words in command_lines([COMMAND, "verify"])
        if "tiny-run.json" in words[3]
    ]
    write([("test_serve_load_config", "small_mapping")], tmp_path)
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    ran = subprocess.run(
        [
            sys.executable,
            "-c",
            RUN_AFTER_TORCH,
            serve_load_cli.__name__,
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
            serve_load_cli.__name__,
            *[local(word, tmp_path) for word in verify[1:]],
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=environment,
    )

    assert ran.returncode == serve_load_cli.EXIT_OK, ran.stderr
    assert re.search(required_pattern(), ran.stdout, flags=re.MULTILINE), ran.stdout
    assert checked.returncode == serve_load_cli.EXIT_OK, checked.stderr
    report = json.loads((tmp_path / "tiny-run.json").read_text(encoding="ascii"))
    assert report["measured"] is True
    assert report["checks"]["mismatched_passes"] == 0


def test_ci_verifies_the_recorded_report_against_its_config(tmp_path, capsys):
    found = writers()
    (recorded,) = [
        words
        for words in command_lines([COMMAND, "verify"])
        if "recorded-serve-load.json" in words[3]
    ]
    parsed = serve_load_cli.build_parser().parse_args(recorded[1:])

    assert str(parsed.report) == EVIDENCE + "recorded-serve-load.json"
    assert str(parsed.config) == EVIDENCE + "recorded-serve-load-config.json"
    keys = [key for key in WRITTEN if key[0] == "test_serve_load_recorded"]
    write(keys, tmp_path)
    for key in keys:
        name, text = WRITTEN[key]
        assert found[key][1] == EVIDENCE + name
        assert (tmp_path / name).read_text(encoding="ascii") == text
    assert serve_load_cli.main([local(word, tmp_path) for word in recorded[1:]]) == 0
    assert capsys.readouterr().out.startswith(
        f"verified_serve_load_measurement={RECORDED_SHA256} "
    )
