"""The installed command of the Day 90 inference platform release.

``gates`` and ``verify`` need only the standard library and git, so the
entry point must load on a host without torch, matplotlib or triton. There
``gates`` must check the definition of done of this checkout, and ``verify``
must accept the recorded audit report. ``demo`` must say why it skips the
radix-serve run. ``audit`` builds a wheel, so no test here runs it.
"""

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from ai_journey import platform_release_cli
from ai_journey.platform_release_demo import TORCH_SKIP
from test_platform_release_gates import in_git_checkout
from test_platform_release_recorded import (
    RECORDED_AUDIT_JSON,
    RECORDED_SHA256,
    SECOND_AUDIT_JSON,
    SECOND_SHA256,
)

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "ai-journey-platform"
ENTRY = "ai_journey.platform_release_cli:main"
PLAN = ROOT / "config/day-90-platform-release.json"
DONE = ROOT / "config/day-90-definition-of-done.json"
# The wheel of the recorded audit, which both recorded reports name.
WHEEL_SHA256 = "2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d"
# A None entry in sys.modules makes every import of that name fail.
BLOCKED = ("torch", "matplotlib", "triton")
WITHOUT = """
import importlib
import sys
for name in sys.argv[1].split(","):
    sys.modules[name] = None
module, attribute = sys.argv[2].split(":")
sys.exit(getattr(importlib.import_module(module), attribute)(sys.argv[3:]))
"""


def scripts():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]["scripts"]


def without_torch(*argv):
    return subprocess.run(
        [sys.executable, "-c", WITHOUT, ",".join(BLOCKED), scripts()[COMMAND]]
        + [str(item) for item in argv],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )


def test_console_script_resolves_to_the_platform_release_cli(capsys):
    entry = scripts()[COMMAND]

    assert entry == ENTRY
    module, attribute = entry.split(":")
    main = getattr(importlib.import_module(module), attribute)
    assert main is platform_release_cli.main
    assert platform_release_cli.PROG == COMMAND
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    usage = capsys.readouterr().out
    assert usage.startswith(f"usage: {COMMAND} ")
    assert "{gates,audit,verify,demo}" in usage


def test_console_script_verifies_both_recorded_audits_without_torch(tmp_path):
    usage = without_torch("--help")

    assert usage.returncode == 0, usage.stderr
    assert usage.stdout.startswith(f"usage: {COMMAND} ")
    for seal, text in (
        (RECORDED_SHA256, RECORDED_AUDIT_JSON),
        (SECOND_SHA256, SECOND_AUDIT_JSON),
    ):
        report = tmp_path / f"{seal[:8]}.json"
        report.write_text(text + "\n", encoding="ascii")
        checked = without_torch("verify", "--report", report, "--config", PLAN)
        assert checked.returncode == platform_release_cli.EXIT_OK, checked.stderr
        assert checked.stdout == (
            f"verified_platform_audit={seal} steps=29 passed=29 "
            "pinned_seals=14/14 commit=bcbe8a372573 "
            f"wheel_sha256={WHEEL_SHA256} numpy_source=find-links isolated=true\n"
        )


@pytest.mark.skipif(not in_git_checkout(), reason="the checkout has no git metadata")
def test_console_script_checks_the_gates_of_this_checkout_without_torch():
    checked = without_torch("gates", "--config", DONE, "--root", ROOT)

    assert checked.returncode == platform_release_cli.EXIT_OK, checked.stderr
    lines = checked.stdout.splitlines()
    assert len(lines) == 11
    assert lines[-1].startswith("gates conditions=10 met=3 partly_met=5 not_met=2 ")
    assert lines[-1].endswith(" missing=0 holds=true")


def test_console_script_demo_skips_radix_serve_without_torch(tmp_path):
    output = tmp_path / "demo"

    ran = without_torch("demo", "--output", output, "--root", ROOT)

    assert ran.returncode == platform_release_cli.EXIT_OK, ran.stderr
    lines = ran.stdout.splitlines()
    assert len(lines) == 11
    assert lines[8] == TORCH_SKIP
    assert lines[-1].startswith("platform_demo passed=true ")
    assert not (output / "radix-serve.json").exists()


def test_the_guide_names_the_console_script():
    text = " ".join(
        (ROOT / "docs/inference-platform-release.md").read_text("utf-8").split()
    )

    assert f"`{COMMAND}`" in text
    assert "An install of the package adds a console script of that name" in text
