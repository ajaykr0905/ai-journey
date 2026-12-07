"""Tests of the host, commit and isolation facts that a Day 90 audit records."""

import json
import os
import platform
import shutil
import site
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey import platform_release_host
from ai_journey.platform_release_host import (
    ISOLATION_PROBE,
    PROBE_FIELDS,
    Redactor,
    git_facts,
    host_facts,
    isolated,
    load_averages,
    other_site_directories,
    parse_probe,
    python_facts,
    utc_now,
)
from ai_journey.platform_release_io import (
    PlatformReleaseError,
    PlatformReleaseUnavailableError,
)
from test_platform_release_gates import git

ROOT = Path(__file__).resolve().parents[1]
SITE = f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
# The probe line of an isolated environment, as the probe prints it.
ISOLATED = {
    "ai_journey_file": f"{SITE}/ai_journey/__init__.py",
    "ai_journey_in_prefix": True,
    "executable_in_prefix": True,
    "numpy_in_prefix": True,
    "numpy_version": "1.26.4",
    "path_entries_in_other_site_packages": 0,
    "path_entries_in_repository": 0,
    "prefix_differs_from_base_prefix": True,
    "python_implementation": "CPython",
    "python_version": "3.11.14",
    "torch_found": False,
    "user_site_enabled": False,
}
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is missing")


def probe(python, cwd, *, environment=None):
    result = subprocess.run(
        [python, "-c", ISOLATION_PROBE, str(ROOT), *other_site_directories()],
        capture_output=True,
        text=True,
        check=False,
        cwd=cwd,
        env=environment,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return parse_probe(result.stdout.strip())


def test_the_clock_prints_utc_to_the_second():
    assert utc_now(lambda: 0.0) == "1970-01-01T00:00:00Z"
    assert utc_now(lambda: 1796620803.9) == "2026-12-07T05:20:03Z"


def test_load_averages_round_to_two_places_or_are_null():
    assert load_averages(lambda: (1.234, 2.0, 3.456)) == [1.23, 2.0, 3.46]
    assert load_averages(lambda: (1.0, 2.0)) is None

    def broken():
        raise OSError("no load average")

    assert load_averages(broken) is None
    here = load_averages()
    assert here is None or (len(here) == 3 and all(value >= 0 for value in here))


def test_macos_facts_come_from_sysctl():
    answers = {
        "machdep.cpu.brand_string": (0, "Apple M3 Pro\n"),
        "hw.memsize": (0, "19327352832\n"),
    }
    calls = []

    def runner(argv):
        calls.append(list(argv))
        return answers[argv[-1]]

    facts = host_facts(runner=runner, system="Darwin")

    assert [call[0] for call in calls] == ["/usr/sbin/sysctl"] * 2
    assert facts["system"] == "Darwin"
    assert (facts["cpu_model"], facts["memory_bytes"]) == ("Apple M3 Pro", 19327352832)
    assert facts["cpu_model_source"] == "sysctl machdep.cpu.brand_string"
    assert facts["memory_source"] == "sysctl hw.memsize"
    assert facts["cpu_count"] == os.cpu_count()
    assert set(facts) == {
        "system",
        "release",
        "platform",
        "machine",
        "cpu_count",
        "cpu_model",
        "cpu_model_source",
        "memory_bytes",
        "memory_source",
    }


def test_a_failed_or_odd_sysctl_leaves_null_facts():
    facts = host_facts(runner=lambda argv: (1, ""), system="Darwin")
    assert (facts["cpu_model"], facts["cpu_model_source"]) == (None, None)
    assert (facts["memory_bytes"], facts["memory_source"]) == (None, None)

    odd = host_facts(runner=lambda argv: (0, "16 GB\n"), system="Darwin")
    assert odd["cpu_model"] == "16 GB"
    assert (odd["memory_bytes"], odd["memory_source"]) == (None, None)


def test_linux_facts_come_from_proc(tmp_path):
    (tmp_path / "cpuinfo").write_text(
        "processor\t: 0\nmodel name\t: Example CPU @ 2.0GHz\n", encoding="utf-8"
    )
    (tmp_path / "meminfo").write_text(
        "MemTotal:       16318780 kB\nMemFree: 1 kB\n", encoding="utf-8"
    )

    facts = host_facts(runner=None, system="Linux", proc=tmp_path)

    assert facts["cpu_model"] == "Example CPU @ 2.0GHz"
    assert facts["cpu_model_source"] == "/proc/cpuinfo model name"
    assert facts["memory_bytes"] == 16318780 * 1024
    assert facts["memory_source"] == "/proc/meminfo MemTotal"
    missing = host_facts(runner=None, system="Linux", proc=tmp_path / "none")
    assert (missing["cpu_model"], missing["memory_bytes"]) == (None, None)


def test_another_system_reports_no_cpu_model_or_memory():
    facts = host_facts(runner=None, system="Windows")

    assert facts["system"] == "Windows"
    assert (facts["cpu_model"], facts["memory_bytes"]) == (None, None)


def test_the_facts_of_this_host_are_real():
    facts = host_facts()

    assert facts["system"] == platform.system()
    assert facts["platform"] == platform.platform()
    assert facts["machine"] == platform.machine()
    if facts["system"] in ("Darwin", "Linux"):
        assert type(facts["memory_bytes"]) is int and facts["memory_bytes"] > 0
    python = python_facts()
    assert python["version"] == platform.python_version()
    assert python["in_virtual_environment"] is (sys.prefix != sys.base_prefix)


def test_the_other_site_directories_hold_this_site_packages():
    found = other_site_directories()

    assert len(found) == len(set(found))
    assert set(site.getsitepackages()) <= set(found)
    assert site.getusersitepackages() in found


def commit_all(root):
    git(root, "add", "--all")
    git(
        root,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "test",
    )


@needs_git
def test_git_facts_name_the_commit_and_count_dirty_entries(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    (root / "a.txt").write_text("a\n", encoding="utf-8")
    commit_all(root)

    clean = git_facts(root)
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert clean["commit"] == head
    assert (clean["dirty"], clean["dirty_entries"]) == (False, 0)
    assert type(clean["commit_time"]) is int and len(clean["tree"]) == 40

    (root / "a.txt").write_text("b\n", encoding="utf-8")
    (root / "new.txt").write_text("c\n", encoding="utf-8")
    dirty = git_facts(root)
    assert (dirty["dirty"], dirty["dirty_entries"]) == (True, 2)
    assert dirty["commit"] == clean["commit"]


@needs_git
def test_git_facts_refuse_a_directory_that_is_no_work_tree(tmp_path):
    with pytest.raises(PlatformReleaseUnavailableError, match="not a git work tree"):
        git_facts(tmp_path)


@needs_git
def test_git_facts_refuse_odd_git_answers(tmp_path):
    root = tmp_path.resolve()

    def answer(stdout, code=0):
        return subprocess.CompletedProcess([], code, stdout=stdout, stderr=b"")

    def odd(argv):
        if "--show-toplevel" in argv:
            return answer(f"{root}\n".encode())
        return answer(b"not-a-commit\n")

    with pytest.raises(PlatformReleaseError, match="unexpected commit"):
        git_facts(root, runner=odd)

    def failing(argv):
        if "--show-toplevel" in argv:
            return answer(f"{root}\n".encode())
        return answer(b"", code=128)

    with pytest.raises(PlatformReleaseError, match="git rev-parse HEAD failed"):
        git_facts(root, runner=failing)


def test_the_probe_sees_that_this_test_process_is_not_isolated(tmp_path):
    # This test runs with the checkout on PYTHONPATH, so the probe must see
    # ai_journey load from the repository, not from an environment prefix.
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    found = probe(sys.executable, tmp_path, environment=environment)

    assert found["ai_journey_in_prefix"] is False
    assert found["path_entries_in_repository"] >= 1
    assert found["python_version"] == platform.python_version()
    assert isolated(found) is False


def test_the_probe_sees_an_isolated_environment(tmp_path):
    venv = tmp_path / "venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    packages = venv / SITE
    for name, body in (
        ("ai_journey", ""),
        ("numpy", '__version__ = "1.26.4"\n'),
    ):
        (packages / name).mkdir(parents=True)
        (packages / name / "__init__.py").write_text(body, encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    environment = {"PATH": str(venv / "bin"), "HOME": str(tmp_path)}

    found = probe(str(venv / "bin/python"), work, environment=environment)

    assert found == {
        **ISOLATED,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
    }
    assert isolated(found) is True


def test_a_probe_line_must_hold_the_exact_fields():
    line = json.dumps(ISOLATED)
    assert parse_probe(line) == ISOLATED
    assert set(PROBE_FIELDS) == set(ISOLATED)

    for bad, message in (
        (None, "no JSON"),
        ("ai_journey", "no JSON"),
        ("[]", "other fields"),
        (json.dumps({**ISOLATED, "extra": 1}), "other fields"),
        (json.dumps({**ISOLATED, "torch_found": 0}), "boolean"),
        (json.dumps({**ISOLATED, "path_entries_in_repository": -1}), "count"),
        (json.dumps({**ISOLATED, "path_entries_in_repository": True}), "count"),
        (json.dumps({**ISOLATED, "numpy_version": "new"}), "version"),
        (json.dumps({**ISOLATED, "python_implementation": "C Python"}), "name"),
        (json.dumps({**ISOLATED, "ai_journey_file": "a" * 201}), "200"),
        ("[" * 5000 + "]" * 5000, "no JSON"),
    ):
        with pytest.raises(PlatformReleaseError, match=message):
            parse_probe(bad)


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("prefix_differs_from_base_prefix", False),
        ("executable_in_prefix", False),
        ("ai_journey_in_prefix", False),
        ("ai_journey_file", "../src/ai_journey/__init__.py"),
        ("numpy_in_prefix", False),
        ("user_site_enabled", True),
        ("path_entries_in_repository", 1),
        ("path_entries_in_other_site_packages", 2),
    ),
)
def test_each_leak_makes_the_environment_not_isolated(key, value):
    assert isolated(ISOLATED) is True
    assert isolated({**ISOLATED, key: value}) is False


def test_torch_in_the_environment_is_no_isolation_fault():
    assert isolated({**ISOLATED, "torch_found": True}) is True


def test_the_redactor_names_each_root_in_both_forms(tmp_path):
    real = Path(os.path.realpath(tmp_path)) / "real"
    (real / "venv").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real)
    redact = Redactor({"output": link, "venv": link / "venv"})

    assert redact(f"{link}/venv/bin/python") == "{venv}/bin/python"
    assert redact(f"{real}/venv/bin/x") == "{venv}/bin/x"
    assert (
        redact(f"{link}/logs/a.txt and {real}/b")
        == "{output}/logs/a.txt and {output}/b"
    )
    assert (
        redact(f"file://{real}/dist/a.whl#sha256=0")
        == "file://{output}/dist/a.whl#sha256=0"
    )
    assert redact(f"{link}er/x") == f"{link}er/x"
    assert redact(f"/x{link}") == f"/x{link}"
    assert redact(f"{link}/venvs") == "{output}/venvs"
    assert redact(f"/usr/bin/git -C {link}") == "/usr/bin/git -C {output}"
    assert redact(None) is None
    assert Redactor({})("/a/b") == "/a/b"


def test_the_redactor_refuses_bad_roots(tmp_path):
    with pytest.raises(PlatformReleaseError, match="bad root name"):
        Redactor({"Output": tmp_path})
    with pytest.raises(PlatformReleaseError, match="must be a Path"):
        Redactor({"output": str(tmp_path)})


def test_the_module_reads_no_host_path_into_its_constants():
    assert "/Users/" not in ISOLATION_PROBE
    assert platform_release_host.PROBE_FILE.fullmatch(ISOLATED["ai_journey_file"])
