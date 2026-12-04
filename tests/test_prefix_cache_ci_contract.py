"""The Linux CI job that runs the Day 87 prefix cache tests.

The Day 87 files start with ``prefix_cache_``, so the globs of the earlier
job ``prefix-cache-cpu`` match them: ``src/ai_journey/prefix*.py`` and
``tests/test_prefix*.py``. That job installs CPU-only torch and the package
with its dependencies, and it runs ruff, ruff format, compileall and pytest
on those globs within 15 minutes. These tests hold that coverage, so a
renamed file or a narrower glob fails here and not first on the runner.
"""

import shlex
from pathlib import Path

from test_matmul_roofline_ci_contract import ci_job

ROOT = Path(__file__).resolve().parents[1]
JOB = "prefix-cache-cpu"
SOURCES = "src/ai_journey/prefix_cache_*.py"
TESTS = "tests/test_prefix_cache_*.py"
GUIDE = ROOT / "docs/prefix-cache-disaggregation-lab.md"


def lines():
    return [line.strip() for line in ci_job(JOB).splitlines()]


def matched(patterns):
    """The repository files that the glob ``patterns`` of a job line match."""

    return {
        path.relative_to(ROOT).as_posix()
        for pattern in patterns
        for path in ROOT.glob(pattern)
    }


def lab_files():
    return matched([SOURCES]) | matched([TESTS])


def test_the_lab_has_the_files_that_the_job_must_cover():
    files = lab_files()

    assert {
        "src/ai_journey/prefix_cache_blocks.py",
        "src/ai_journey/prefix_cache_cli.py",
        "src/ai_journey/prefix_cache_verify.py",
        "tests/test_prefix_cache_guide.py",
        "tests/test_prefix_cache_package.py",
        Path(__file__).resolve().relative_to(ROOT).as_posix(),
    } <= files
    assert len(matched([SOURCES])) == 8


def test_the_prefix_job_checks_every_day_87_file_with_ruff_and_pytest():
    job = ci_job(JOB)
    found = {}
    for line in lines():
        for start in ("ruff check", "ruff format --check", "python -m pytest -q"):
            if line.startswith(f"{start} "):
                found[start] = shlex.split(line)[len(start.split()) :]

    assert "timeout-minutes: 15" in job
    assert (
        "python -m pip install torch --index-url https://download.pytorch.org/whl/cpu"
        in job
    )
    assert "python -m compileall -q src tests" in job
    assert set(found) == {"ruff check", "ruff format --check", "python -m pytest -q"}
    for start, patterns in found.items():
        covered = matched(patterns)
        assert matched([TESTS]) <= covered, start
        if start.startswith("ruff "):
            assert matched([SOURCES]) <= covered, start


def test_the_guide_names_the_job_that_runs_its_tests():
    guide = " ".join(GUIDE.read_text(encoding="utf-8").split())

    assert (
        f"The CI job `{JOB}` runs the tests of this lab and of the earlier prefix "
        "lab on a Linux runner with CPU-only torch."
    ) in guide
