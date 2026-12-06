"""Deployment readiness of the Day 89 radix prefix reuse lab.

Each source, test, guide and config of the lab is a required file. So is
each repository module that a lab module or a lab test imports, at any
depth. An import inside a function counts as well.
"""

import json
import sys
from pathlib import Path

from test_spec_decode_readiness import imported, lab_files

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from deployment_readiness_check import check_readiness  # noqa: E402

SOURCES = "src/ai_journey/radix_serve_*.py"
TESTS = "tests/test_radix_serve_*.py"
GUIDE = "docs/radix-serve-lab.md"
CONFIG = "config/day-89-radix-serve.json"


def test_readiness_requires_every_radix_serve_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = lab_files(SOURCES, TESTS)
    reused = imported(SOURCES, TESTS) - lab
    expected = lab | reused | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/radix_serve_engine.py",
        "src/ai_journey/radix_serve_cli.py",
        "src/ai_journey/radix_serve_bench.py",
        "src/ai_journey/radix_serve_verify.py",
        "tests/test_radix_serve_recorded.py",
        "tests/test_radix_serve_package.py",
        "tests/test_radix_serve_ci_contract.py",
        "tests/test_radix_serve_readiness.py",
    } <= lab
    assert {
        "src/ai_journey/transformer_lab.py",
        "src/ai_journey/memory_access_report.py",
        "tests/test_matmul_roofline_ci_contract.py",
        "tests/test_spec_decode_readiness.py",
    } <= reused
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
