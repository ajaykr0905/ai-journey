"""Deployment readiness of the Day 88 speculative decoding lab.

Each source, test, guide and config of the lab is a required file. So is
each repository module that a lab module or a lab test imports, directly or
through other repository modules. A missing helper at any depth then fails
the configured check too. The walk reads every node of each module, so an
import inside a function counts as well.
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from deployment_readiness_check import check_readiness  # noqa: E402

SOURCES = "src/ai_journey/spec_decode_*.py"
TESTS = "tests/test_spec_decode_*.py"
GUIDE = "docs/speculative-decoding-lab.md"
CONFIG = "config/day-88-spec-decode.json"


def direct(path):
    """The repository files that the module at ``path`` names in an import."""

    found = set()
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            names = [f"ai_journey.{node.module}"]
        elif isinstance(node, ast.ImportFrom) and node.level == 1:
            names = [f"ai_journey.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module == "ai_journey":
            names = [f"ai_journey.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        for name in names:
            if name.startswith("ai_journey."):
                found.add(f"src/{name.replace('.', '/')}.py")
            elif name.startswith("test_"):
                found.add(f"tests/{name}.py")
    return found


def imported(*patterns):
    """Each repository file that the files of ``patterns`` import, at any depth."""

    pending = [
        path.relative_to(ROOT).as_posix()
        for pattern in patterns
        for path in ROOT.glob(pattern)
    ]
    seen = set(pending)
    found = set()
    while pending:
        for name in direct(pending.pop()):
            found.add(name)
            if name not in seen and (ROOT / name).is_file():
                seen.add(name)
                pending.append(name)
    return found


def lab_files(*patterns):
    return {
        path.relative_to(ROOT).as_posix()
        for pattern in patterns
        for path in ROOT.glob(pattern)
    }


def test_the_import_walk_follows_each_form_and_each_depth():
    walked = imported("src/ai_journey/spec_decode_engine.py")

    # spec_decode_engine imports transformer_lab, which imports
    # tokenizer_codec, which imports tokenizer_io.
    assert {
        "src/ai_journey/transformer_lab.py",
        "src/ai_journey/tokenizer_codec.py",
        "src/ai_journey/tokenizer_io.py",
    } <= walked
    assert "src/ai_journey/spec_decode_cli.py" in direct(
        "tests/test_spec_decode_package.py"
    )
    assert "tests/test_spec_decode_config.py" in direct(
        "tests/test_spec_decode_recorded.py"
    )


def test_readiness_requires_every_spec_decode_file():
    config = json.loads((ROOT / "config/deployment_readiness.json").read_bytes())
    lab = lab_files(SOURCES, TESTS)
    reused = imported(SOURCES, TESTS) - lab
    expected = lab | reused | {GUIDE, CONFIG}

    assert {
        "src/ai_journey/spec_decode_cli.py",
        "src/ai_journey/spec_decode_engine.py",
        "src/ai_journey/spec_decode_ngram.py",
        "src/ai_journey/spec_decode_verify.py",
        "tests/test_spec_decode_recorded.py",
        "tests/test_spec_decode_package.py",
        "tests/test_spec_decode_ci_contract.py",
        "tests/test_spec_decode_readiness.py",
    } <= lab
    assert {
        "src/ai_journey/inference_speculative.py",
        "src/ai_journey/serve_load_engine.py",
        "src/ai_journey/transformer_cache.py",
        "src/ai_journey/transformer_lab.py",
        "src/ai_journey/tokenizer_codec.py",
        "src/ai_journey/tokenizer_io.py",
        "src/ai_journey/serving_observation.py",
        "src/ai_journey/serving_trace.py",
        "tests/test_matmul_roofline_ci_contract.py",
    } <= reused
    assert all((ROOT / path).is_file() for path in expected)
    assert expected <= set(config["required_files"])
    report = check_readiness(ROOT, config)
    assert report["ready"], report["checks"]
