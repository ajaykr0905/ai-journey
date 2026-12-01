"""Deployment readiness of the Day 84 FSDP sharding and ZeRO memory lab.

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

SOURCES = "src/ai_journey/fsdp_*.py"
TESTS = "tests/test_fsdp_*.py"
GUIDE = "docs/fsdp-sharding-lab.md"
CONFIG = "config/day-84-fsdp-model.json"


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


def test_readiness_requires_every_fsdp_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = {
        path.relative_to(ROOT).as_posix()
        for pattern in (SOURCES, TESTS)
        for path in ROOT.glob(pattern)
    }
    reused = imported(SOURCES) | imported(TESTS)
    expected = lab | reused | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/fsdp_cli.py",
        "src/ai_journey/fsdp_memory.py",
        "src/ai_journey/fsdp_shard.py",
        "src/ai_journey/fsdp_verify.py",
        "tests/test_fsdp_package.py",
        "tests/test_fsdp_ci_contract.py",
        "tests/test_fsdp_readiness.py",
    } <= lab
    # The globs of the lab and of its CI job also match the Day 55 planner
    # and its test.
    assert {"src/ai_journey/fsdp_planning.py", "tests/test_fsdp_planning.py"} <= lab
    # Earlier modules that lab files import. distributed_capacity was not a
    # required file before Day 84.
    assert {
        "src/ai_journey/distributed_capacity.py",
        "src/ai_journey/zero_planning.py",
        "src/ai_journey/ddp_runtime.py",
        "src/ai_journey/pipeline_handoff_probe.py",
    } <= reused
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
