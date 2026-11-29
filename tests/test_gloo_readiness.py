"""Deployment readiness of the Day 83 gloo all-reduce lab.

Each source, test, guide and config of the lab is a required file. So is each
earlier module that a lab module imports, and each test module that a lab
test imports, so a missing helper fails the configured check too.
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from deployment_readiness_check import check_readiness  # noqa: E402

SOURCES = "src/ai_journey/gloo_*.py"
TESTS = "tests/test_gloo_*.py"
GUIDE = "docs/gloo-allreduce-lab.md"
CONFIG = "config/day-83-gloo-allreduce.json"


def imported(pattern):
    """The repository files that the modules of ``pattern`` import."""

    found = set()
    for path in ROOT.glob(pattern):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                found.add(f"src/ai_journey/{node.module}.py")
            names = []
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            for name in names:
                if name.startswith("ai_journey."):
                    found.add(f"src/{name.replace('.', '/')}.py")
                elif name.startswith("test_"):
                    found.add(f"tests/{name}.py")
    return found


def test_readiness_requires_every_gloo_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = {
        path.relative_to(ROOT).as_posix()
        for pattern in (SOURCES, TESTS)
        for path in ROOT.glob(pattern)
    }
    reused = imported(SOURCES) | imported(TESTS)
    expected = lab | reused | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/gloo_cli.py",
        "src/ai_journey/gloo_launch.py",
        "src/ai_journey/gloo_worker.py",
        "src/ai_journey/gloo_verify.py",
        "tests/test_gloo_recorded.py",
        "tests/test_gloo_package.py",
        "tests/test_gloo_ci_contract.py",
        "tests/test_gloo_readiness.py",
    } <= lab
    assert {
        "src/ai_journey/gpu_timing_fit.py",
        "src/ai_journey/memory_access_benchmark.py",
        "src/ai_journey/serving_analysis.py",
        "tests/test_matmul_roofline_ci_contract.py",
    } <= reused
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
