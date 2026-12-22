"""Deployment readiness of the replica dispatch lab.

Each source, test, guide and config of the lab is a required file. So is
each repository module that a lab module or a lab test imports, at any
depth. The pinned config also names the recorded Day 87 report that the lab
reads, so that report is a required file too.
"""

import json
import sys
from pathlib import Path

from ai_journey.dispatch_config import load_config
from test_spec_decode_readiness import imported, lab_files

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from deployment_readiness_check import check_readiness  # noqa: E402

SOURCES = "src/ai_journey/dispatch_*.py"
TESTS = "tests/test_dispatch_*.py"
GUIDE = "docs/replica-dispatch-lab.md"
CONFIG = "config/dispatch.json"


def test_readiness_requires_every_dispatch_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = lab_files(SOURCES, TESTS)
    reused = imported(SOURCES, TESTS) - lab
    read = {load_config(ROOT / CONFIG).source_path}
    expected = lab | reused | read | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/dispatch_draws.py",
        "src/ai_journey/dispatch_replicas.py",
        "src/ai_journey/dispatch_central.py",
        "src/ai_journey/dispatch_load.py",
        "src/ai_journey/dispatch_report.py",
        "src/ai_journey/dispatch_verify.py",
        "src/ai_journey/dispatch_cli.py",
        "tests/test_dispatch_package.py",
        "tests/test_dispatch_ci_contract.py",
        "tests/test_dispatch_readiness.py",
    } <= lab
    assert {
        "src/ai_journey/arrivals_draws.py",
        "src/ai_journey/arrivals_queue.py",
        "src/ai_journey/arrivals_services.py",
        "src/ai_journey/latency_tails_verify.py",
        "src/ai_journey/kernel_launch_io.py",
        "tests/test_matmul_roofline_ci_contract.py",
        "tests/test_spec_decode_readiness.py",
    } <= reused
    assert read == {"config/day-90-recorded-serve-load-report.json"}
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
