"""Deployment readiness of the Day 90 retrospective ledger.

Each source, test, guide and config of the lab is a required file. So is
each repository module that a lab module or a lab test imports, at any
depth. The ledger reads the other files from git objects, not from the
working tree, so they are not part of this list.
"""

import json
import sys
from pathlib import Path

from test_spec_decode_readiness import imported, lab_files

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from deployment_readiness_check import check_readiness  # noqa: E402

SOURCES = "src/ai_journey/retro_*.py"
TESTS = "tests/test_retro_*.py"
GUIDE = "docs/retrospective-90-days.md"
CONFIG = "config/day-90-retrospective.json"


def test_readiness_requires_every_retro_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = lab_files(SOURCES, TESTS)
    reused = imported(SOURCES, TESTS) - lab
    expected = lab | reused | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/retro_cli.py",
        "src/ai_journey/retro_git.py",
        "src/ai_journey/retro_report.py",
        "src/ai_journey/retro_verify.py",
        "tests/test_retro_git.py",
        "tests/test_retro_package.py",
        "tests/test_retro_ci_contract.py",
        "tests/test_retro_readiness.py",
    } <= lab
    assert {
        "src/ai_journey/kernel_launch_io.py",
        "src/ai_journey/paged_kv_cli.py",
        "tests/test_matmul_roofline_ci_contract.py",
        "tests/test_spec_decode_readiness.py",
    } <= reused
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
