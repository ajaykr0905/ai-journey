"""Deployment readiness of the Day 90 inference platform release.

Each source, test, guide and config of the release is a required file. So
is each repository module that a release module or a release test imports,
at any depth. The demo reads its inputs from the checkout, so each input
file is a required file too.
"""

import json
import sys
from pathlib import Path

from ai_journey.platform_release_demo import INPUTS
from test_spec_decode_readiness import imported, lab_files

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from deployment_readiness_check import check_readiness  # noqa: E402

SOURCES = "src/ai_journey/platform_release_*.py"
TESTS = "tests/test_platform_release_*.py"
GUIDE = "docs/inference-platform-release.md"
# The audit plan, the definition of done, the demo config and the recorded
# reports with their configs.
CONFIGS = "config/day-90-*.json"
RETRO_CONFIG = "config/day-90-retrospective.json"


def test_readiness_requires_every_platform_release_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = lab_files(SOURCES, TESTS)
    reused = imported(SOURCES, TESTS) - lab
    configs = lab_files(CONFIGS) - {RETRO_CONFIG}
    expected = lab | reused | configs | set(INPUTS) | {GUIDE}

    assert {
        "src/ai_journey/platform_release_audit.py",
        "src/ai_journey/platform_release_cli.py",
        "src/ai_journey/platform_release_demo.py",
        "src/ai_journey/platform_release_verify.py",
        "tests/test_platform_release_recorded.py",
        "tests/test_platform_release_package.py",
        "tests/test_platform_release_ci_contract.py",
        "tests/test_platform_release_readiness.py",
    } <= lab
    assert {
        "src/ai_journey/kernel_launch_io.py",
        "src/ai_journey/serving_recovery_cli.py",
        "tests/test_matmul_roofline_ci_contract.py",
        "tests/test_spec_decode_readiness.py",
    } <= reused
    assert len(configs) == 11
    assert {
        "config/day-90-platform-release.json",
        "config/day-90-definition-of-done.json",
        "config/day-90-demo-radix-serve.json",
    } <= configs
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
