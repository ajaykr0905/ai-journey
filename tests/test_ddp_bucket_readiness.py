"""Deployment readiness of the Day 84 DDP gradient bucketing lab.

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

SOURCES = "src/ai_journey/ddp_bucket_*.py"
TESTS = "tests/test_ddp_bucket_*.py"
GUIDE = "docs/ddp-gradient-bucketing-lab.md"
CONFIG = "config/day-84-ddp-bucketing.json"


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
                if node.module == "ai_journey":
                    names = [f"ai_journey.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            for name in names:
                if name.startswith("ai_journey."):
                    found.add(f"src/{name.replace('.', '/')}.py")
                elif name.startswith("test_"):
                    found.add(f"tests/{name}.py")
    return found


def test_readiness_requires_every_ddp_bucket_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = {
        path.relative_to(ROOT).as_posix()
        for pattern in (SOURCES, TESTS)
        for path in ROOT.glob(pattern)
    }
    reused = imported(SOURCES) | imported(TESTS)
    expected = lab | reused | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/ddp_bucket_cli.py",
        "src/ai_journey/ddp_bucket_sim.py",
        "src/ai_journey/ddp_bucket_worker.py",
        "src/ai_journey/ddp_bucket_verify.py",
        "tests/test_ddp_bucket_recorded.py",
        "tests/test_ddp_bucket_package.py",
        "tests/test_ddp_bucket_ci_contract.py",
        "tests/test_ddp_bucket_readiness.py",
    } <= lab
    # Earlier modules that lab files import. gpt2_config and gpt2_model were
    # not required files before Day 84.
    assert {
        "src/ai_journey/gpt2_config.py",
        "src/ai_journey/gpt2_model.py",
        "src/ai_journey/training_models.py",
        "src/ai_journey/ddp_launch.py",
        "src/ai_journey/kernel_metal_cli.py",
    } <= reused
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
