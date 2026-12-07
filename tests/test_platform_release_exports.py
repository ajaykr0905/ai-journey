"""The recorded measured reports that the Day 90 audit verifies, as plain files.

Four earlier labs pin one measured report each as a test constant, with the
config of that run: the Day 87 load test, the Day 88 speculative decoding
lab, the Day 89 radix prefix reuse lab and the Day 86 Metal paged attention
lab. The clean-environment audit must give those reports to the installed
commands from a directory outside the repository, with no test module on
the path. So each report and its config are also files in ``config/``.

These tests keep each file equal to its constant, byte for byte. A report
file is the canonical JSON of the constant and one newline, as each CI job
writes it. A config file is the mapping that the CI job writes, as JSON with
an indent of 2. If a constant changes, run this module as a script to write
the files again.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import test_metal_paged_recorded
import test_radix_serve_recorded
import test_serve_load_recorded
import test_spec_decode_recorded
from ai_journey import metal_paged_cli, radix_serve_cli, serve_load_cli, spec_decode_cli

ROOT = Path(__file__).resolve().parents[1]
# Each lab: the module of its recorded test, the mapping of the config of the
# run, the module of its command and the report seal (report_sha256).
EXPORTS = {
    "serve-load": (
        test_serve_load_recorded,
        lambda: test_serve_load_recorded.recorded_config().to_mapping(),
        serve_load_cli,
        "3df3156ebbf3ab7ea29ad07435aafa42ac2de2036fb594854d0a9e8cd689c667",
    ),
    "spec-decode": (
        test_spec_decode_recorded,
        lambda: test_spec_decode_recorded.recorded_config().to_mapping(),
        spec_decode_cli,
        "9af977348a2539490e2cf2ea141d30c02e3df217e89c0bc8f3f7c5bd3763d93f",
    ),
    "radix-serve": (
        test_radix_serve_recorded,
        test_radix_serve_recorded.recorded_mapping,
        radix_serve_cli,
        "7b8c30fc0754be6bfac9a7d93d60170962b6b438b5696954db87336d68d2b4ea",
    ),
    "metal-paged": (
        test_metal_paged_recorded,
        lambda: test_metal_paged_recorded.RECORDED_CONFIG,
        metal_paged_cli,
        "870913aee97bb39bfd1c027f1eb26d3b34544861127e0aa6e234260d29dc7fb1",
    ),
}
VERIFIED = {
    "serve-load": "verified_serve_load_measurement",
    "spec-decode": "verified_spec_decode_measurement",
    "radix-serve": "verified_radix_serve_measurement",
    "metal-paged": "verified_metal_paged_measurement",
}
WITHOUT_TORCH = """
import importlib
import sys
sys.modules["torch"] = None
module = importlib.import_module(sys.argv[1])
sys.exit(module.main(["verify", "--report", sys.argv[2], "--config", sys.argv[3]]))
"""


def report_path(lab):
    return ROOT / f"config/day-90-recorded-{lab}-report.json"


def config_path(lab):
    return ROOT / f"config/day-90-recorded-{lab}-config.json"


def report_bytes(lab):
    return (EXPORTS[lab][0].RECORDED_REPORT_JSON + "\n").encode("ascii")


def config_bytes(lab):
    return (json.dumps(EXPORTS[lab][1](), indent=2) + "\n").encode("ascii")


@pytest.mark.parametrize("lab", sorted(EXPORTS))
def test_each_report_file_is_its_test_constant_byte_for_byte(lab):
    data = report_path(lab).read_bytes()

    assert data == report_bytes(lab)
    report = json.loads(data)
    assert report["report_sha256"] == EXPORTS[lab][3]
    assert "/Users/" not in data.decode("ascii")


@pytest.mark.parametrize("lab", sorted(EXPORTS))
def test_each_config_file_is_the_config_of_its_recorded_run(lab):
    data = config_path(lab).read_bytes()

    assert data == config_bytes(lab)
    assert json.loads(data) == EXPORTS[lab][1]()


@pytest.mark.parametrize("lab", sorted(EXPORTS))
def test_each_lab_command_verifies_its_files(lab, capsys):
    module = EXPORTS[lab][2]
    argv = ["verify", "--report", str(report_path(lab))]
    argv += ["--config", str(config_path(lab))]

    assert module.main(argv) == module.EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith(f"{VERIFIED[lab]}={EXPORTS[lab][3]} ")


def test_the_files_verify_in_a_process_without_torch():
    for lab in sorted(EXPORTS):
        module = EXPORTS[lab][2].__name__
        result = subprocess.run(
            [sys.executable, "-c", WITHOUT_TORCH, module]
            + [str(report_path(lab)), str(config_path(lab))],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        )
        assert result.returncode == 0, (lab, result.stderr)
        assert result.stdout.startswith(f"{VERIFIED[lab]}={EXPORTS[lab][3]} "), lab


if __name__ == "__main__":
    for name in sorted(EXPORTS):
        report_path(name).write_bytes(report_bytes(name))
        config_path(name).write_bytes(config_bytes(name))
