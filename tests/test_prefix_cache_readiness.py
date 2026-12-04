"""Deployment readiness of the Day 87 prefix cache lab.

Each source, test, guide and config of the lab is a required file. So is each
earlier module that a lab module imports, and each test module that a lab
test imports, so a missing helper fails the configured check too.

The earlier prefix lab test ``tests/test_prefix_ci_contract.py`` also
wants every ``src/ai_journey/prefix*.py`` and ``tests/test_prefix*.py`` file
listed, and these files match its globs.
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from deployment_readiness_check import check_readiness  # noqa: E402

SOURCES = "src/ai_journey/prefix_cache_*.py"
TESTS = "tests/test_prefix_cache_*.py"
GUIDE = "docs/prefix-cache-disaggregation-lab.md"
CONFIG = "config/day-87-prefix-cache.json"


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


def test_readiness_requires_every_prefix_cache_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = {
        path.relative_to(ROOT).as_posix()
        for pattern in (SOURCES, TESTS)
        for path in ROOT.glob(pattern)
    }
    reused = imported(SOURCES) | imported(TESTS)
    expected = lab | reused | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/prefix_cache_blocks.py",
        "src/ai_journey/prefix_cache_cli.py",
        "src/ai_journey/prefix_cache_disagg.py",
        "src/ai_journey/prefix_cache_verify.py",
        "tests/test_prefix_cache_guide.py",
        "tests/test_prefix_cache_package.py",
        "tests/test_prefix_cache_ci_contract.py",
        "tests/test_prefix_cache_readiness.py",
    } <= lab
    assert {
        "src/ai_journey/collective_config.py",
        "src/ai_journey/inference_paging.py",
        "src/ai_journey/kernel_metal_cli.py",
        "src/ai_journey/triton_tc_config.py",
        "tests/test_matmul_roofline_ci_contract.py",
    } <= reused
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
