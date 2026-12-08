"""The Linux CI job of the Day 89 radix prefix reuse lab.

The job ``radix-serve-contracts`` installs CPU-only torch, so the tests run
on a Linux runner where MPS is not available. The job fails when a test
skips for a reason other than MPS. The installed ``run`` of the documented
command requires MPS, so it must exit 3 there and write nothing. Then the
installed ``run`` serves one tiny config on the CPU. That run checks
correctness only: the job requires its counts and zero mismatched
sequences, and it requires no time, rate or saving. The installed
``verify`` binds that report to its config, and it checks the recorded
report of the tests. Every file of the job goes to its evidence folder, not
to the checkout.
"""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from ai_journey import radix_serve_cli
from ai_journey.radix_serve_config import MODES, load_config, request_count
from test_matmul_roofline_ci_contract import ci_job
from test_radix_serve_config import small_mapping
from test_radix_serve_recorded import (
    RECORDED_REPORT_JSON,
    RECORDED_SHA256,
    recorded_mapping,
)

ROOT = Path(__file__).resolve().parents[1]
JOB = "radix-serve-contracts"
# The Day 89 radix cache job comes right before this job.
PREVIOUS = "radix-cache-contracts"
# The Day 90 platform release job was appended right after this job.
NEXT = "platform-release-contracts"
SOURCES = "src/ai_journey/radix_serve_*.py"
TESTS = "tests/test_radix_serve_*.py"
EVIDENCE = "$RUNNER_TEMP/radix-serve-evidence/"
WORKSPACE = "$GITHUB_WORKSPACE/"
PINNED = ROOT / "config/day-89-radix-serve.json"
COMMAND = "ai-journey-radix-serve"
GUIDE = ROOT / "docs/radix-serve-lab.md"
MPS_SKIP = "needs an Apple GPU that torch reports through MPS"
TINY_NAME = "day-89-radix-serve-ci-correctness"
TINY = {**small_mapping(), "name": TINY_NAME}
# Each file that a job line writes from a test module: the module, the name
# it imports, the file in the evidence folder and the exact text.
WRITTEN = {
    ("test_radix_serve_config", "small_mapping"): (
        "tiny-config.json",
        json.dumps(TINY) + "\n",
    ),
    ("test_radix_serve_recorded", "RECORDED_REPORT_JSON"): (
        "recorded-radix-serve.json",
        RECORDED_REPORT_JSON + "\n",
    ),
    ("test_radix_serve_recorded", "recorded_mapping"): (
        "recorded-radix-serve-config.json",
        json.dumps(recorded_mapping()) + "\n",
    ),
}
# torch imports with the real platform name. Then this host gives the
# platform name of the Linux runner, and MPS is neither built nor available,
# as in the CPU-only torch wheel of the runner. Then the job code runs.
WRITE_AFTER_TORCH = """
import platform
import sys
import torch
platform.system = lambda: "Linux"
torch.backends.mps.is_built = lambda: False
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
torch.backends.mps.is_built = lambda: False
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


def installed_runs():
    """Each installed run line as its parser arguments and its redirect."""

    found = []
    for words in command_lines([COMMAND, "run"]):
        redirect = next(
            index for index, word in enumerate(words) if word in (">", "2>")
        )
        found.append((words[1:redirect], words[redirect], words[redirect + 1 :]))
    return found


def pinned_run():
    """The run of the pinned config: its arguments and its stderr file."""

    (found,) = [run for run in installed_runs() if run[1] == "2>"]
    arguments, _, rest = found
    assert rest[1:] == ["||", "status=$?"]
    return arguments, rest[0]


def tiny_run():
    """The tiny run: its arguments and its stdout file."""

    (found,) = [run for run in installed_runs() if run[1] == ">"]
    arguments, _, rest = found
    assert len(rest) == 1
    return arguments, rest[0]


def grep_pattern(target):
    """The pattern that the job greps in ``target`` with ``grep -E`` or ``-Ex``."""

    (words,) = [
        words
        for flag in ("-E", "-Ex")
        for words in command_lines(["grep", flag])
        if words[3:] == [target]
    ]
    return words[1], words[2]


def skip_check():
    """The ``python -c`` line that reads the JUnit file of the tests."""

    (words,) = [
        words for words in command_lines(["python", "-c"]) if "xml.etree" in words[2]
    ]
    assert words[3:] == [f"{EVIDENCE}pytest.xml"]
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


def after_torch(arguments, evidence):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            RUN_AFTER_TORCH,
            radix_serve_cli.__name__,
            *[local(word, evidence) for word in arguments],
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def results(path, skips, count=None):
    """Write a JUnit file with one passed test and a skip for each message."""

    cases = '<testcase classname="tests.test_radix_serve_tree" name="test_passes" />'
    for number, message in enumerate(skips):
        cases += (
            f'<testcase classname="tests.test_radix_serve_engine" name="test_{number}">'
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


def test_the_radix_serve_job_follows_the_radix_cache_job():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    jobs = re.findall(
        r"^  ([a-z0-9-]+):$", workflow.split("\njobs:\n", 1)[1], flags=re.MULTILINE
    )

    assert jobs.count(JOB) == 1
    assert jobs[jobs.index(JOB) - 1] == PREVIOUS
    assert jobs[jobs.index(JOB) + 1] == NEXT


def test_ci_gates_the_radix_serve_lab_with_cpu_only_torch():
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
        "if: always()",
        "name: radix-serve-contracts-evidence",
    ):
        assert command in job, command
    assert Path(__file__).resolve() in set(ROOT.glob(TESTS))
    assert {path.name for path in ROOT.glob(TESTS)} >= {
        "test_radix_serve_engine.py",
        "test_radix_serve_recorded.py",
        "test_radix_serve_package.py",
    }


def test_ci_fails_on_a_skip_that_does_not_need_mps(tmp_path):
    code = skip_check()

    def check(path):
        return subprocess.run(
            [sys.executable, "-c", code, str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    assert MPS_SKIP in code
    passed = check(results(tmp_path / "mps.xml", [MPS_SKIP] * 3))
    none = check(results(tmp_path / "none.xml", []))
    other = check(results(tmp_path / "other.xml", [MPS_SKIP, "needs torch"]))
    counted = check(results(tmp_path / "counted.xml", [MPS_SKIP], count=2))

    assert passed.returncode == 0, passed.stderr
    assert none.returncode == 0, none.stderr
    assert other.returncode != 0 and "needs torch" in other.stderr
    assert counted.returncode != 0 and "AssertionError" in counted.stderr


def test_the_installed_run_of_the_documented_command_stops_without_mps(tmp_path):
    arguments, stderr = pinned_run()
    run = radix_serve_cli.build_parser().parse_args(arguments)
    documented = [
        shlex.split(line)[3:]
        for line in GUIDE.read_text(encoding="utf-8").splitlines()
        if line.startswith(f"python -m {radix_serve_cli.__name__} run ")
    ]
    (guide,) = [radix_serve_cli.build_parser().parse_args(argv) for argv in documented]
    flag, pattern = grep_pattern(stderr)

    assert str(run.config) == WORKSPACE + "config/day-89-radix-serve.json"
    assert Path(local(str(run.config), tmp_path)) == PINNED
    assert ROOT / guide.config == PINNED
    assert run.require_mps is guide.require_mps is True
    assert str(run.output) == EVIDENCE + "pinned-run.json"
    assert stderr == EVIDENCE + "pinned-run-unavailable.txt"
    assert flag == "-Ex"
    assert 'test "$status" -eq 3' in lines()
    assert f'test ! -e "{run.output}"' in lines()
    tmp_path.joinpath("evidence").mkdir()
    evidence = tmp_path / "evidence"

    stopped = after_torch(arguments, evidence)

    assert stopped.returncode == radix_serve_cli.EXIT_UNAVAILABLE, stopped.stderr
    assert stopped.stdout == ""
    assert re.fullmatch(pattern, stopped.stderr.rstrip("\n")), stopped.stderr
    assert stopped.stderr.endswith(": pytorch_without_mps\n")
    assert re.fullmatch(
        pattern, "radix-serve run unavailable: the run requires MPS: mps_unavailable"
    )
    assert not (evidence / "pinned-run.json").exists()


def test_ci_runs_one_tiny_cpu_config_for_correctness_only(tmp_path):
    arguments, stdout = tiny_run()
    run = radix_serve_cli.build_parser().parse_args(arguments)
    (verify,) = (
        radix_serve_cli.build_parser().parse_args(words[1:])
        for words in command_lines([COMMAND, "verify"])
        if "tiny-run.json" in words[3]
    )
    found = writers()
    write([("test_radix_serve_config", "small_mapping")], tmp_path)
    tiny = load_config(tmp_path / "tiny-config.json")
    pinned = load_config(PINNED)
    passes = tiny.load.warmup + tiny.load.repeats
    sides = len(MODES) * len(tiny.workloads.workloads) * len(tiny.load.batch_sizes)
    timed = sides * tiny.load.repeats
    checked = sides * passes
    sequences = sum(
        len(MODES) * len(tiny.load.batch_sizes) * passes * request_count(workload)
        for workload in tiny.workloads.workloads
    )

    assert {key: target for key, (_, target) in found.items()} == {
        key: EVIDENCE + name for key, (name, _) in WRITTEN.items()
    }
    assert str(run.config) == str(verify.config) == EVIDENCE + "tiny-config.json"
    assert str(run.output) == str(verify.report) == EVIDENCE + "tiny-run.json"
    assert stdout == EVIDENCE + "tiny-run.txt"
    assert run.require_mps is False
    assert tiny.name == TINY_NAME
    assert tiny.load.devices == ("cpu",)
    assert tiny.load.batch_sizes == (1, 2)
    assert (timed, checked, sequences) == (72, 96, 384)
    assert tiny.statement == pinned.statement
    assert grep_pattern(stdout) == (
        "-E",
        f"^radix_serve_measurement=[0-9a-f]{{64}} devices=cpu skipped=none "
        f"timed_passes={timed} checked_passes={checked} "
        f"checked_sequences={sequences} mismatched_sequences=0 "
        "scope=local_engine_this_host ",
    )
    # The job requires counts only. No grep names a time, a rate or a saving.
    for line in lines():
        if line.startswith("grep "):
            for word in ("_ms", "ttft", "tpot", "throughput", "saved", "load_"):
                assert word not in line, line
    # Each file that the job writes goes to its evidence folder.
    for line in lines():
        words = shlex.split(line) if line.startswith(("ai-journey-", "python")) else []
        for flag in (">", "2>", "--output"):
            if flag in words:
                assert words[words.index(flag) + 1].startswith(EVIDENCE), line


def test_the_tiny_ci_run_passes_its_checks_on_this_host(tmp_path):
    arguments, _ = tiny_run()
    (verify,) = [
        words
        for words in command_lines([COMMAND, "verify"])
        if "tiny-run.json" in words[3]
    ]
    _, pattern = grep_pattern(tiny_run()[1])
    write([("test_radix_serve_config", "small_mapping")], tmp_path)

    ran = after_torch(arguments, tmp_path)
    checked = after_torch(verify[1:], tmp_path)

    assert ran.returncode == radix_serve_cli.EXIT_OK, ran.stderr
    assert re.search(pattern, ran.stdout, flags=re.MULTILINE), ran.stdout
    assert checked.returncode == radix_serve_cli.EXIT_OK, checked.stderr
    assert checked.stdout.startswith("verified_radix_serve_measurement=")
    report = json.loads((tmp_path / "tiny-run.json").read_text(encoding="ascii"))
    assert report["measured"] is True
    assert report["checks"]["mismatched_sequences"] == 0
    assert report["devices"]["run"] == ["cpu"]
    assert report["devices"]["skipped"] == {}


def test_ci_verifies_the_recorded_report_against_its_config(tmp_path, capsys):
    found = writers()
    (recorded,) = [
        words
        for words in command_lines([COMMAND, "verify"])
        if "recorded-radix-serve.json" in words[3]
    ]
    parsed = radix_serve_cli.build_parser().parse_args(recorded[1:])

    assert str(parsed.report) == EVIDENCE + "recorded-radix-serve.json"
    assert str(parsed.config) == EVIDENCE + "recorded-radix-serve-config.json"
    keys = [key for key in WRITTEN if key[0] == "test_radix_serve_recorded"]
    write(keys, tmp_path)
    for key in keys:
        name, text = WRITTEN[key]
        assert found[key][1] == EVIDENCE + name
        assert (tmp_path / name).read_text(encoding="ascii") == text
    assert radix_serve_cli.main([local(word, tmp_path) for word in recorded[1:]]) == 0
    assert capsys.readouterr().out.startswith(
        f"verified_radix_serve_measurement={RECORDED_SHA256} devices=cpu,mps "
    )
