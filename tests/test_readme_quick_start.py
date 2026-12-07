"""The README Quick start installs what its commands need before they run.

The console scripts and the test suite of the Quick start import
``ai_journey``, and only an install puts that package on the path. Thus the
Quick start must run the install step of the CI job ``test`` before its first
console script and before the test suite. Most test modules import pytest,
and neither requirements.txt nor the package installs it. The CI job ``test``
installs one pinned pytest before its unit tests. Thus the Quick start must
install the same pin before the test suite. Each console script of the Quick
start must be a script of pyproject.toml, and each script file must exist.

The classes use unittest, so the discovery of the CI job ``test`` runs them.
"""

import re
import shlex
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTALL = "python -m pip install -e ."
UNIT_TESTS = ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]


def quick_start_commands():
    """Each command of the Quick start bash block, as a list of words."""

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## Quick start\n", 1)[1].split("\n## ", 1)[0]
    (block,) = re.findall(r"```bash\n(.*?)```", section, flags=re.DOTALL)
    lines = block.replace("\\\n", " ").splitlines()
    return [shlex.split(line) for line in lines if line.strip()]


def ci_job(name):
    """The text of one job of the workflow, up to the next job."""

    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = workflow.split(f"\n  {name}:\n", 1)[1]
    following = re.search(r"^  \S", job, flags=re.MULTILINE)
    return job if following is None else job[: following.start()]


def imports_the_package(words):
    return words[0].startswith("ai-journey-") or words[:3] == [
        "python",
        "-m",
        "unittest",
    ]


class QuickStartInstallTests(unittest.TestCase):
    def test_the_install_is_the_install_step_of_the_ci_test_job(self):
        self.assertIn(f"run: {INSTALL}\n", ci_job("test"))
        self.assertEqual(quick_start_commands().count(shlex.split(INSTALL)), 1)

    def test_the_install_comes_before_each_command_that_imports_the_package(self):
        commands = quick_start_commands()
        users = [
            index for index, words in enumerate(commands) if imports_the_package(words)
        ]

        self.assertGreater(len(users), 1)
        self.assertLess(commands.index(shlex.split(INSTALL)), min(users))
        self.assertEqual(commands[-1], UNIT_TESTS)

    def test_the_pytest_pin_of_the_ci_test_job_comes_before_the_test_suite(self):
        job = ci_job("test")
        pins = sorted(set(re.findall(r"\bpytest==[0-9][\w.]*", job)))
        commands = quick_start_commands()

        self.assertEqual(len(pins), 1, pins)
        self.assertLess(job.index(pins[0]), job.index(f"run: {shlex.join(UNIT_TESTS)}"))
        install = ["python", "-m", "pip", "install", pins[0]]
        self.assertEqual(commands.count(install), 1)
        self.assertLess(commands.index(install), commands.index(UNIT_TESTS))

    def test_each_command_names_a_declared_script_or_a_file_of_the_repository(self):
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = pyproject["project"]["scripts"]
        consoles = [
            words[0]
            for words in quick_start_commands()
            if words[0].startswith("ai-journey-")
        ]
        files = [
            words[1]
            for words in quick_start_commands()
            if words[:1] == ["python"] and words[1].startswith("scripts/")
        ]

        self.assertEqual(
            sorted(set(consoles)),
            [
                "ai-journey-day-34",
                "ai-journey-day-35",
                "ai-journey-day-38",
                "ai-journey-gpt2-train",
            ],
        )
        for name in consoles:
            module = scripts[name].split(":", 1)[0]
            self.assertTrue(
                (ROOT / "src" / f"{module.replace('.', '/')}.py").is_file(), name
            )
        self.assertGreater(len(files), 20)
        for path in files:
            self.assertTrue((ROOT / path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
