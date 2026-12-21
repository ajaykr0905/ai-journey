"""Tests of the report and verify commands of the open-loop arrivals lab."""

import json
from pathlib import Path

import pytest

from ai_journey.arrivals_cli import (
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    PROG,
    build_parser,
    main,
)
from ai_journey.kernel_launch_io import canonical_json_bytes
from ai_journey.memory_access_report import report_digest
from test_arrivals_report import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/arrivals.json"


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


def test_report_prints_each_load_and_writes_a_verified_file(capsys, tmp_path):
    output = tmp_path / "arrivals.json"
    code, out, _ = run(
        capsys, "report", "--config", str(CONFIG), "--output", str(output)
    )

    assert code == EXIT_OK
    assert len(out) == 14
    assert out[-1].startswith(f"arrivals={PINNED_SHA256} ")
    code, out, _ = run(
        capsys, "verify", "--config", str(CONFIG), "--report", str(output)
    )
    assert code == EXIT_OK
    assert out == [
        f"verified_arrivals={PINNED_SHA256} loads=4 requests=400 steady_loads=3"
    ]


def test_a_tampered_report_is_rejected_with_exit_1(capsys, tmp_path):
    output = tmp_path / "arrivals.json"
    assert (
        run(capsys, "report", "--config", str(CONFIG), "--output", str(output))[0] == 0
    )
    report = json.loads(output.read_bytes())
    report["loads"][0]["waited"] = 0
    report["report_sha256"] = report_digest(report)
    output.write_bytes(canonical_json_bytes(report) + b"\n")

    code, _, err = run(
        capsys, "verify", "--config", str(CONFIG), "--report", str(output)
    )
    assert code == EXIT_REJECTED and "rejected" in err


def test_a_report_with_other_bytes_is_rejected(capsys, tmp_path):
    output = tmp_path / "arrivals.json"
    assert (
        run(capsys, "report", "--config", str(CONFIG), "--output", str(output))[0] == 0
    )
    output.write_text(json.dumps(json.loads(output.read_bytes()), indent=1))

    code, _, err = run(
        capsys, "verify", "--config", str(CONFIG), "--report", str(output)
    )
    assert code == EXIT_REJECTED and "canonical" in err


def test_an_output_over_an_input_is_refused_and_prints_nothing(capsys):
    code, out, err = run(
        capsys, "report", "--config", str(CONFIG), "--output", str(CONFIG)
    )

    assert code == EXIT_INVALID and "alias" in err
    assert out == []


def test_a_missing_source_under_another_root_is_invalid(capsys, tmp_path):
    code, _, err = run(
        capsys, "report", "--config", str(CONFIG), "--root", str(tmp_path)
    )

    assert code == EXIT_INVALID and "invalid" in err


def test_the_parser_uses_the_command_name_and_no_abbreviations():
    parser = build_parser()

    assert parser.prog == PROG == "ai-journey-arrivals"
    with pytest.raises(SystemExit):
        parser.parse_args(["report", "--conf", str(CONFIG)])


def test_the_help_names_each_part_of_the_report(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])

    assert stopped.value.code == 0
    text = " ".join(capsys.readouterr().out.split()).replace("- ", "-")
    for words in ("closed-loop sender", "connection sweep", "fixed concurrency"):
        assert words in text, words
