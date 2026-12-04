"""The ddp_bucket_cli commands, their exit codes and the files they write.

One test runs ``run`` for real on gloo ranks with a one-round tiny config
and an injected load reader, so that report is synthetic. ``run`` must exit
3 and write nothing when torch.distributed or gloo is missing.
"""

import json
from pathlib import Path

import pytest

from ai_journey.ddp_bucket_cli import (
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REJECTED,
    EXIT_UNAVAILABLE,
    distributed_unavailable,
    main,
)
from ai_journey.ddp_bucket_io import load_report, save_report
from ai_journey.ddp_bucket_sim import DdpBucketError
from ai_journey.ddp_bucket_verify import DdpBucketVerificationError
from ai_journey.memory_access_plan import canonical_json_bytes
from test_ddp_bucket_worker import tiny_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/day-84-ddp-bucketing.json"


def write_config(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.to_mapping()))
    return path


def test_simulate_prints_both_layouts_without_torch(capsys):
    assert main(["simulate", "--config", str(CONFIG), "--bucket-cap-mb", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("simulate model=mlp cap=1 bucket_bytes_cap=1048576")
    assert [line.split()[1] for line in lines[1:]] == ["construction"] + ["rebuilt"] * 3
    assert "parameters=7,6,5,4" in lines[2]
    assert main(["simulate", "--config", str(CONFIG), "--model", "gpt2"]) == 0
    assert "cap=default" in capsys.readouterr().out
    assert main(["simulate", "--config", str(CONFIG), "--bucket-cap-mb", "x"]) == 2
    assert main(["simulate", "--config", str(CONFIG), "--bucket-cap-mb", "0"]) == 2
    assert main(["simulate", "--config", str(CONFIG) + ".missing"]) == EXIT_INVALID


def test_run_without_gloo_exits_3_and_writes_nothing(tmp_path, monkeypatch, capsys):
    output = tmp_path / "out" / "report.json"
    command = ["run", "--config", str(CONFIG), "--output", str(output)]
    assert main(command, unavailable=lambda: "the gloo backend is not available") == (
        EXIT_UNAVAILABLE
    )
    assert "unavailable" in capsys.readouterr().err
    dist = pytest.importorskip("torch.distributed")
    assert distributed_unavailable() is None
    monkeypatch.setattr(dist, "is_gloo_available", lambda: False)
    assert distributed_unavailable() == "the gloo backend is not available"
    assert main(command) == EXIT_UNAVAILABLE
    monkeypatch.setattr(dist, "is_available", lambda: False)
    assert main(command) == EXIT_UNAVAILABLE
    assert not output.parent.exists()


def test_run_refuses_unusable_outputs_before_it_starts(tmp_path, monkeypatch):
    config = write_config(tmp_path, tiny_config())
    available = {"unavailable": lambda: None}
    assert (
        main(["run", "--config", str(config), "--output", str(config)], **available)
        == 2
    )
    folder = tmp_path / "folder"
    folder.mkdir()
    assert (
        main(["run", "--config", str(config), "--output", str(folder)], **available)
        == 2
    )
    monkeypatch.setenv("DDP_SET_LAST_BUCKET_CAP", "1")
    output = tmp_path / "report.json"
    assert (
        main(["run", "--config", str(config), "--output", str(output)], **available)
        == 2
    )
    assert not output.exists()


def test_a_real_run_publishes_a_report_that_verifies(tmp_path, capsys):
    pytest.importorskip("torch.distributed")
    config = tiny_config(scaling={"rounds": 1})
    config_path = write_config(tmp_path, config)
    output = tmp_path / "reports" / "report.json"
    loads = iter([(1.0, 2.0, 3.0)] * 10)
    code = main(
        ["run", "--config", str(config_path), "--output", str(output)],
        load_average=lambda: next(loads),
    )
    printed = capsys.readouterr().out.splitlines()
    assert code == EXIT_OK
    assert printed[0].startswith("plan config=") and printed[-1].startswith(
        "ddp_bucket_synthetic_load_averages="
    )
    assert any(line.split()[1] == "efficiency" for line in printed)
    report, summary = load_report(output, config=config)
    assert summary["check_exact_cases"] == 12 and report["measured"] is False
    assert main(["verify", "--report", str(output), "--config", str(config_path)]) == 0
    verified = capsys.readouterr().out.strip()
    assert verified.startswith("verified_ddp_bucket_synthetic_load_averages=")
    # The caps of the efficiencies print in numeric order after a reload too.
    assert verified.removeprefix("verified_") == printed[-1]
    assert verified.index("cap1=") < verified.index("cap25=")
    (tmp_path / "other").mkdir()
    other = write_config(tmp_path / "other", tiny_config())
    assert main(["verify", "--report", str(output), "--config", str(other)]) == 1
    text = output.read_bytes()
    pretty = tmp_path / "pretty.json"
    pretty.write_text(json.dumps(json.loads(text), indent=1) + "\n")
    assert main(["verify", "--report", str(pretty)]) == EXIT_REJECTED
    tampered = tmp_path / "tampered.json"
    tampered.write_bytes(text.replace(b'"measured":false', b'"measured":true', 1))
    assert main(["verify", "--report", str(tampered)]) == EXIT_REJECTED
    broken = tmp_path / "broken.json"
    broken.write_bytes(text[:-10])
    assert main(["verify", "--report", str(broken)]) == EXIT_INVALID
    with pytest.raises(DdpBucketError):
        save_report(config_path, report, protected=(config_path,))
    with pytest.raises(DdpBucketVerificationError):
        save_report(tmp_path / "unsealed.json", {**report, "report_sha256": "0" * 64})
    link = tmp_path / "link.json"
    link.symlink_to(output)
    with pytest.raises(DdpBucketError):
        load_report(link)
    assert output.read_bytes() == canonical_json_bytes(report) + b"\n"


def test_the_summary_line_prints_caps_in_numeric_order():
    from ai_journey.ddp_bucket_cli import summary_line

    values = {"1": 0.5, "100": 0.4, "25": 0.3, "5": 0.2}
    summary = {
        "largest_world_size": 4,
        "efficiency_at_largest": {"weak": dict(values), "strong": dict(values)},
        "measured": True,
        "report_sha256": "0" * 64,
        "check_exact_cases": 30,
        "check_cases": 30,
        "correctness_max_abs_error": 2.4e-07,
        "correctness_bound": 1e-05,
        "torch_version": "2.15.0",
        "load_average_before": [1.0, 2.0, 3.0],
        "load_average_after": [1.0, 2.0, 3.0],
    }
    line = summary_line("verified_ddp_bucket", summary)
    caps = [
        word.split("=")[0] for word in line.split() if word.startswith("efficiency")
    ]
    assert caps == [
        f"efficiency_{mode}_4_cap{cap}"
        for mode in ("strong", "weak")
        for cap in (1, 5, 25, 100)
    ]
