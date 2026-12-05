"""Tests of the paged_kv_cli simulate, waste and verify commands and exit codes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey import paged_kv_cli
from ai_journey.kernel_launch_io import canonical_json_bytes
from ai_journey.paged_kv_config import load_config
from ai_journey.paged_kv_report import DIGEST_FIELD, build_report, seal_report

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/day-86-paged-kv.json"
LOADS = (1.25, 2.5, 3.75)


def run(capsys, *argv):
    code = paged_kv_cli.main(list(argv), load_average=lambda: LOADS)
    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err


def test_simulate_replays_an_example_step_by_step(capsys):
    code, lines, _ = run(capsys, "simulate", "--example", "figure-8")

    assert code == paged_kv_cli.EXIT_OK
    assert lines[0].startswith("example name=figure-8 block_size=4 gpu_blocks=9")
    assert (
        'step=1 op=append target=A1 words="fathers" position=7 physical=3 '
        "allocated=3 copied_from=1 free=0,2,4,5,6,8"
    ) in lines
    assert 'block 1 refcount=1 words="years ago our mothers"' in lines
    assert 'block 7 refcount=2 words="Four score and seven"' in lines
    assert "sharing used_blocks=3 unshared_blocks=4" in lines
    assert lines[-1].endswith("load_1m_5m_15m=1.25,2.50,3.75 timed=false")


def test_simulate_runs_a_length_set_fcfs_with_preemption(capsys):
    code, lines, _ = run(
        capsys,
        "simulate",
        "--set",
        "alpaca-synthetic",
        "--requests",
        "64",
        "--mode",
        "recompute",
        "--config",
        str(CONFIG_PATH),
        "--gpu-blocks",
        "120",
    )

    assert code == paged_kv_cli.EXIT_OK
    assert lines[0] == (
        "run set=alpaca-synthetic requests=64 mode=recompute block_size=16 "
        "gpu_blocks=120 cpu_blocks=120 arrival_step=0"
    )
    events = [line for line in lines if line.startswith("event ")]
    assert any(" preempt " in line and "mode=recompute" in line for line in events)
    assert any(" restore " in line for line in events)
    summary = next(line for line in lines if line.startswith("summary "))
    assert "verified=64/64" in summary and "swap_outs=0" in summary


def test_the_default_pool_is_the_declared_budget(capsys):
    code, lines, _ = run(
        capsys,
        "simulate",
        "--set",
        "sharegpt-synthetic",
        "--requests",
        "96",
        "--config",
        str(CONFIG_PATH),
    )
    report = build_report(load_config(CONFIG_PATH))
    swap = report["simulation"]["runs"][0]["summary"]

    assert code == paged_kv_cli.EXIT_OK
    assert "gpu_blocks=983 cpu_blocks=983" in lines[0]
    summary = next(line for line in lines if line.startswith("summary "))
    assert f"steps={swap['steps']} " in summary
    assert f"swap_outs={swap['swap_outs']} " in summary
    assert f"peak_cpu_blocks={swap['peak_cpu_blocks']} " in summary


@pytest.mark.parametrize(
    "argv",
    [
        ["simulate", "--set", "alpaca-mean"],
        [
            "simulate",
            "--set",
            "alpaca-mean",
            "--config",
            str(CONFIG_PATH),
            "--requests",
            "0",
        ],
        [
            "simulate",
            "--set",
            "alpaca-mean",
            "--config",
            str(CONFIG_PATH),
            "--requests",
            "513",
        ],
        [
            "simulate",
            "--set",
            "sharegpt-mean",
            "--config",
            str(CONFIG_PATH),
            "--gpu-blocks",
            "20",
        ],
        [
            "simulate",
            "--set",
            "sharegpt-synthetic",
            "--config",
            str(CONFIG_PATH),
            "--cpu-blocks",
            "0",
        ],
        [
            "simulate",
            "--set",
            "alpaca-mean",
            "--config",
            str(CONFIG_PATH),
            "--block-size",
            "0",
        ],
        [
            "simulate",
            "--set",
            "alpaca-mean",
            "--config",
            str(CONFIG_PATH),
            "--gpu-blocks",
            "0",
        ],
        [
            "simulate",
            "--set",
            "alpaca-mean",
            "--config",
            str(CONFIG_PATH),
            "--block-size",
            "257",
        ],
        ["waste", "--config", "missing.json"],
        ["verify", "--report", "missing.json"],
    ],
)
def test_invalid_inputs_exit_2(capsys, argv):
    code, lines, error = run(capsys, *argv)

    assert code == paged_kv_cli.EXIT_INVALID
    assert lines == [] and "failed" in error


@pytest.mark.parametrize(
    "argv",
    [
        ["simulate"],
        ["simulate", "--example", "figure-10"],
        ["simulate", "--example", "figure-6", "--set", "alpaca-mean"],
        ["simulate", "--exam", "figure-6"],
        ["waste"],
    ],
)
def test_usage_errors_exit_2_through_argparse(argv):
    with pytest.raises(SystemExit) as raised:
        paged_kv_cli.main(argv)
    assert raised.value.code == 2


def test_waste_prints_the_derivation_the_rows_and_the_paper_values(capsys):
    code, lines, _ = run(capsys, "waste", "--config", str(CONFIG_PATH))

    assert code == paged_kv_cli.EXIT_OK
    assert lines[0] == (
        "derive model=OPT-13B kv_bytes_per_token = 2 x 40 layers x 40 heads x 128 "
        "head_dim x 2 bytes = 819200 (800.000000 KiB)"
    )
    # 7 x 330, 7 x 169 and 7 x 1549 slots of 819,200 bytes, the tail, no free.
    assert (
        "waste set=sharegpt-mean scheme=contiguous-2048 batch=7 limited_by=memory "
        "used=14.69% reserved=7.52% internal=68.94% external=8.85% free=0.00% "
        "used_mib=1804.7 reserved_mib=924.2 internal_mib=8471.1 external_mib=1088.0 "
        "free_mib=0.0"
    ) in lines
    assert 7 * 330 * 819_200 / 2**20 == 1804.6875
    assert (1804.6875 + 7 * 169 * 0.78125 + 7 * 1549 * 0.78125 + 1088) == 12 * 1024
    assert "figure3 request=A chunk=2048 used=8 reserved=2 internal=2038" in lines
    assert (
        'reference where="Figure 13" row=sharegpt orca_max=7.00 vllm=30.42 '
        "status=declared"
    ) in lines
    assert lines[-1] == paged_kv_cli.BOUNDARY_LINE
    assert len([line for line in lines if line.startswith("waste ")]) == 16


def test_waste_writes_a_report_that_verify_accepts(capsys, tmp_path):
    output = tmp_path / "reports" / "day-86.json"
    code, lines, _ = run(
        capsys, "waste", "--config", str(CONFIG_PATH), "--output", str(output)
    )
    sealed = seal_report(build_report(load_config(CONFIG_PATH)))

    assert code == paged_kv_cli.EXIT_OK
    assert output.read_bytes() == canonical_json_bytes(sealed) + b"\n"
    assert lines[-1].startswith(f"paged_kv_report={sealed[DIGEST_FIELD]} ")
    for extra in ([], ["--config", str(CONFIG_PATH)]):
        code, lines, _ = run(capsys, "verify", "--report", str(output), *extra)
        assert code == paged_kv_cli.EXIT_OK
        assert lines == [
            f"verified_paged_kv={sealed[DIGEST_FIELD]} config=day-86-paged-kv "
            "examples=6 example_steps=79 runs=4 verified_sequences=1216/1216 "
            f"preemptions={sealed['summary']['preemptions']} waste_rows=16 "
            f"{paged_kv_cli.BOUNDARY_LINE}"
        ]


def test_waste_writes_no_report_when_the_config_draws_too_few_requests(
    capsys, tmp_path
):
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["synthetic"]["requests"] = 64
    config = tmp_path / "short.json"
    config.write_text(json.dumps(raw), encoding="utf-8")
    output = tmp_path / "report.json"
    code, lines, error = run(
        capsys, "waste", "--config", str(config), "--output", str(output)
    )

    assert code == paged_kv_cli.EXIT_INVALID and "needs 96" in error
    assert lines == [] and not output.exists()


def test_waste_never_writes_over_its_config(capsys, tmp_path):
    config = tmp_path / "config.json"
    config.write_bytes(CONFIG_PATH.read_bytes())
    code, _, error = run(
        capsys, "waste", "--config", str(config), "--output", str(config)
    )

    assert code == paged_kv_cli.EXIT_INVALID and "alias" in error
    assert config.read_bytes() == CONFIG_PATH.read_bytes()


def test_verify_rejects_tampered_and_reformatted_reports(capsys, tmp_path):
    sealed = seal_report(build_report(load_config(CONFIG_PATH)))
    tampered = dict(sealed)
    tampered["summary"] = {**sealed["summary"], "preemptions": 0}
    path = tmp_path / "tampered.json"
    path.write_bytes(canonical_json_bytes(tampered) + b"\n")
    code, _, error = run(capsys, "verify", "--report", str(path))
    assert code == paged_kv_cli.EXIT_REJECTED and "digest" in error

    path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")
    code, _, error = run(capsys, "verify", "--report", str(path))
    assert code == paged_kv_cli.EXIT_REJECTED and "canonical" in error


# A child interpreter with numpy and torch blocked runs one command, then
# names every loaded module whose name holds "metal".
BLOCKED = (
    "import sys\n"
    "sys.modules['numpy'] = None\n"
    "sys.modules['torch'] = None\n"
    "from ai_journey import paged_kv_cli\n"
    "code = paged_kv_cli.main(sys.argv[1:])\n"
    "metal = sorted(name for name in sys.modules if 'metal' in name)\n"
    "print('metal_modules=' + ','.join(metal))\n"
    "raise SystemExit(code)\n"
)


def run_blocked(*argv):
    return subprocess.run(
        [sys.executable, "-c", BLOCKED, *argv],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )


def test_the_commands_need_no_numpy_torch_or_metal_module(tmp_path):
    # The lab needs no GPU. An import of a Metal lab would load numpy, and a
    # host without numpy would then exit 1, the code of a rejected report.
    sealed = seal_report(build_report(load_config(CONFIG_PATH)))
    report = tmp_path / "report.json"
    report.write_bytes(canonical_json_bytes(sealed) + b"\n")
    config = tmp_path / "config.json"
    config.write_bytes(CONFIG_PATH.read_bytes())

    verified = run_blocked("verify", "--report", str(report), "--config", str(config))
    assert verified.returncode == paged_kv_cli.EXIT_OK, verified.stderr
    lines = verified.stdout.splitlines()
    assert lines[0].startswith(f"verified_paged_kv={sealed[DIGEST_FIELD]} ")
    assert lines[1:] == ["metal_modules="]

    refused = run_blocked("waste", "--config", str(config), "--output", str(config))
    assert refused.returncode == paged_kv_cli.EXIT_INVALID
    assert "alias" in refused.stderr and "Traceback" not in refused.stderr
    assert refused.stdout.splitlines() == ["metal_modules="]
    assert config.read_bytes() == CONFIG_PATH.read_bytes()
