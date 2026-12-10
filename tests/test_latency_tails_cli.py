"""The latency tails command line: output lines, files and exit codes."""

import json
from pathlib import Path

import pytest

from ai_journey.latency_tails_cli import (
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    PROG,
    build_parser,
    main,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "latency-tails.json"
SEAL = "fe59ace3705e75484c23481c6d23ec804d1c130b69da62c7420d5c5f2359cff4"


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


def test_report_prints_the_tails_and_writes_a_verified_file(capsys, tmp_path):
    output = tmp_path / "tails.json"
    code, lines, _ = run(
        capsys, "report", "--config", str(CONFIG), "--output", str(output)
    )

    assert code == EXIT_OK
    assert len(lines) == 20
    assert (
        lines[-1]
        == f"latency_tails={SEAL} tails=72 maximum=18 no_interval=54 new_measurement=false"
    )
    code, lines, _ = run(
        capsys, "verify", "--report", str(output), "--config", str(CONFIG)
    )
    assert code == EXIT_OK
    assert lines == [
        f"verified_latency_tails={SEAL} sides=6 tails=72 maximum=18 no_interval=54"
    ]


def test_plan_prints_twelve_rows(capsys):
    code, lines, _ = run(capsys, "plan", "--config", str(CONFIG))

    assert code == EXIT_OK
    assert len(lines) == 12
    assert "plan p99 level=0.95 below_maximum=100 with_interval=368 passes=46" in lines
    assert (
        lines[-1]
        == "plan p99.9 level=0.99 below_maximum=1000 with_interval=5296 passes=662"
    )


def test_a_tampered_report_is_rejected_with_exit_1(capsys, tmp_path):
    output = tmp_path / "tails.json"
    assert main(["report", "--config", str(CONFIG), "--output", str(output)]) == EXIT_OK
    report = json.loads(output.read_text(encoding="ascii"))
    report["plan"][0]["passes"] = 1
    output.write_text(json.dumps(report), encoding="ascii")
    capsys.readouterr()

    code, _, err = run(
        capsys, "verify", "--report", str(output), "--config", str(CONFIG)
    )
    assert code == EXIT_REJECTED
    assert "rejected" in err


def test_a_report_with_other_bytes_is_rejected(capsys, tmp_path):
    output = tmp_path / "tails.json"
    assert main(["report", "--config", str(CONFIG), "--output", str(output)]) == EXIT_OK
    output.write_text(
        output.read_text(encoding="ascii").strip() + "  \n", encoding="ascii"
    )
    capsys.readouterr()

    code, _, err = run(
        capsys, "verify", "--report", str(output), "--config", str(CONFIG)
    )
    assert code == EXIT_REJECTED and "canonical" in err


def test_outputs_over_the_inputs_are_refused(capsys):
    code, out, err = run(
        capsys, "report", "--config", str(CONFIG), "--output", str(CONFIG)
    )
    assert code == EXIT_INVALID and "alias" in err
    assert out == []
    source = ROOT / "config" / "day-90-recorded-serve-load-report.json"
    code, _, _ = run(capsys, "report", "--config", str(CONFIG), "--output", str(source))
    assert code == EXIT_INVALID


def test_a_missing_source_under_another_root_is_invalid(capsys, tmp_path):
    code, _, err = run(
        capsys, "report", "--config", str(CONFIG), "--root", str(tmp_path)
    )
    assert code == EXIT_INVALID and "invalid" in err


def test_the_parser_uses_the_command_name_and_no_abbreviations():
    parser = build_parser()

    assert parser.prog == PROG == "ai-journey-latency-tails"
    assert parser.format_usage().startswith("usage: ai-journey-latency-tails ")
    with pytest.raises(SystemExit) as stop:
        parser.parse_args(["report", "--conf", str(CONFIG)])
    assert stop.value.code == 2
