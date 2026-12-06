"""Deployment readiness of the Day 89 radix cache scheduling lab.

Each source, test, guide and config of the lab is a required file. So is
each repository module that a lab module or a lab test imports, at any
depth. The pinned config also names the Day 87 config whose workloads it
runs, so that config is a required file too.
"""

import json
import sys
from pathlib import Path

from ai_journey.radix_cache_config import load_config
from test_spec_decode_readiness import imported, lab_files

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from deployment_readiness_check import check_readiness  # noqa: E402

SOURCES = "src/ai_journey/radix_cache_*.py"
TESTS = "tests/test_radix_cache_*.py"
GUIDE = "docs/radix-cache-scheduling-lab.md"
CONFIG = "config/day-89-radix-cache.json"


def test_readiness_requires_every_radix_cache_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = lab_files(SOURCES, TESTS)
    reused = imported(SOURCES, TESTS) - lab
    read = {f"config/{load_config(ROOT / CONFIG).workloads.file}"}
    expected = lab | reused | read | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/radix_cache_tree.py",
        "src/ai_journey/radix_cache_cli.py",
        "src/ai_journey/radix_cache_schedule.py",
        "src/ai_journey/radix_cache_verify.py",
        "tests/test_radix_cache_cli.py",
        "tests/test_radix_cache_package.py",
        "tests/test_radix_cache_ci_contract.py",
        "tests/test_radix_cache_readiness.py",
    } <= lab
    assert {
        "src/ai_journey/kernel_metal_cli.py",
        "tests/test_matmul_roofline_ci_contract.py",
        "tests/test_spec_decode_readiness.py",
    } <= reused
    assert read == {"config/day-87-prefix-cache.json"}
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
