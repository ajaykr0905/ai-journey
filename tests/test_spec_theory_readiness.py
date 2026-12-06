"""Deployment readiness of the Day 88 speculative decoding theory lab.

Each source, test, guide and config of the lab is a required file. So is
each repository module that a lab module or a lab test imports, at any
depth. The cost model also reads the two earlier configs that the pinned
config names, so they are required files too.
"""

import json
import sys
from pathlib import Path

from ai_journey.spec_theory_config import load_config
from test_spec_decode_readiness import imported, lab_files

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from deployment_readiness_check import check_readiness  # noqa: E402

SOURCES = "src/ai_journey/spec_theory_*.py"
TESTS = "tests/test_spec_theory_*.py"
GUIDE = "docs/speculative-decoding-theory-lab.md"
CONFIG = "config/day-88-spec-theory.json"


def test_readiness_requires_every_spec_theory_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = lab_files(SOURCES, TESTS)
    reused = imported(SOURCES, TESTS) - lab
    read = {
        f"config/{item.file}" for item in load_config(ROOT / CONFIG).cost.references
    }
    expected = lab | reused | read | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/spec_theory_acceptance.py",
        "src/ai_journey/spec_theory_cli.py",
        "src/ai_journey/spec_theory_cost.py",
        "src/ai_journey/spec_theory_verify.py",
        "tests/test_spec_theory_cli.py",
        "tests/test_spec_theory_package.py",
        "tests/test_spec_theory_ci_contract.py",
        "tests/test_spec_theory_readiness.py",
    } <= lab
    assert {
        "src/ai_journey/inference_speculative.py",
        "src/ai_journey/inference_work.py",
        "src/ai_journey/kernel_metal_cli.py",
        "src/ai_journey/triton_tc_config.py",
        "src/ai_journey/serving_observation.py",
        "src/ai_journey/serving_trace.py",
        "tests/test_matmul_roofline_ci_contract.py",
        "tests/test_spec_decode_readiness.py",
    } <= reused
    assert read == {"config/day-61-inference-plan.json", "config/day-82-triton-tc.json"}
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
