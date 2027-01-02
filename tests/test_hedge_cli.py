"""Tests of the report and verify commands of the hedged requests lab."""

import json
from pathlib import Path

import pytest

from ai_journey.kernel_launch_io import canonical_json_bytes
from ai_journey.memory_access_report import report_digest
from ai_journey.hedge_cli import (
    EXIT_INTERRUPTED,
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    PROG,
    build_parser,
    main,
)
from test_hedge_report import PINNED_SHA256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/hedge.json"
VERIFIED = f"verified_hedge={PINNED_SHA256} rows=12 requests=1000 delays=3 modes=2"


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    output = tmp_path_factory.mktemp("hedge") / "hedge.json"
    assert main(["report", "--config", str(CONFIG), "--output", str(output)]) == 0
    return output.read_bytes()


def test_report_prints_each_row_and_writes_a_verified_file(capsys, tmp_path):
    output = tmp_path / "hedge.json"
    code, out, _ = run(
        capsys, "report", "--config", str(CONFIG), "--output", str(output)
    )

    assert code == EXIT_OK
    assert len(out) == 13
    assert out[-1].startswith(f"hedge={PINNED_SHA256} ")
    code, out, _ = run(
        capsys, "verify", "--config", str(CONFIG), "--report", str(output)
    )
    assert code == EXIT_OK
    assert out == [VERIFIED]


def test_a_tampered_report_is_rejected_with_exit_1(capsys, tmp_path, written):
    output = tmp_path / "hedge.json"
    report = json.loads(written)
    report["rows"][5]["hedged"][3]["waited"] = 0
    report["report_sha256"] = report_digest(report)
    output.write_bytes(canonical_json_bytes(report) + b"\n")

    code, _, err = run(
        capsys, "verify", "--config", str(CONFIG), "--report", str(output)
    )
    assert code == EXIT_REJECTED and "rejected" in err


def test_a_report_with_other_bytes_is_rejected(capsys, tmp_path, written):
    output = tmp_path / "hedge.json"
    output.write_text(json.dumps(json.loads(written), indent=1))

    code, _, err = run(
        capsys, "verify", "--config", str(CONFIG), "--report", str(output)
    )
    assert code == EXIT_REJECTED and "canonical" in err


def test_a_report_that_is_not_json_is_rejected(capsys, tmp_path):
    output = tmp_path / "hedge.json"
    output.write_text("{", encoding="utf-8")

    code, _, err = run(
        capsys, "verify", "--config", str(CONFIG), "--report", str(output)
    )
    assert code == EXIT_REJECTED and "rejected" in err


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


def test_a_bad_config_is_invalid(capsys, tmp_path):
    config = tmp_path / "config" / "hedge.json"
    config.parent.mkdir()
    data = json.loads(CONFIG.read_bytes())
    data["modes"] = ["both"]
    config.write_text(json.dumps(data), encoding="utf-8")

    code, _, err = run(capsys, "report", "--config", str(config), "--root", str(ROOT))
    assert code == EXIT_INVALID and "modes" in err


def test_an_interrupt_exits_130(capsys, monkeypatch):
    def stop(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr("ai_journey.hedge_cli.sealed_report", stop)

    code, _, err = run(capsys, "report", "--config", str(CONFIG))
    assert code == EXIT_INTERRUPTED and "interrupted" in err


def test_the_parser_uses_the_command_name_and_no_abbreviations():
    parser = build_parser()

    assert parser.prog == PROG == "ai-journey-hedge"
    with pytest.raises(SystemExit):
        parser.parse_args(["report", "--conf", str(CONFIG)])


def test_the_help_names_the_hedge_and_the_modes(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])

    assert stopped.value.code == 0
    text = " ".join(capsys.readouterr().out.split()).replace("- ", "-")
    for words in (
        "hedge delay",
        "the least work left",
        "the first response wins",
        "hedge rate",
        "extra work",
        "cancel and no-cancel",
    ):
        assert words in text, words
