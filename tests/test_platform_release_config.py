"""Tests of the strict Day 90 audit plan and the seals that it pins."""

import copy
import json
import tomllib
from pathlib import Path

import pytest

import test_paged_kv_package
import test_prefix_cache_package
import test_radix_cache_package
import test_spec_theory_cli
from ai_journey import telemetry_traces_cli
from ai_journey.kernel_launch_io import canonical_sha256
from ai_journey.platform_release_config import (
    SETUP_STEPS,
    load_config,
    parse_config,
    read_config,
)
from ai_journey.platform_release_io import PlatformReleaseError
from test_platform_release_exports import EXPORTS

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-90-platform-release.json"
# The seal that each earlier lab pins for its own config, by audit step.
PINNED_BY_LABS = {
    "paged-kv-waste": test_paged_kv_package.PINNED_SHA256,
    "paged-kv-verify": test_paged_kv_package.PINNED_SHA256,
    "prefix-cache-disaggregate": test_prefix_cache_package.PINNED_SHA256,
    "prefix-cache-verify": test_prefix_cache_package.PINNED_SHA256,
    "spec-theory-cost": test_spec_theory_cli.PINNED_SHA256,
    "spec-theory-verify": test_spec_theory_cli.PINNED_SHA256,
    "radix-cache-schedule": test_radix_cache_package.PINNED_SHA256,
    "radix-cache-verify": test_radix_cache_package.PINNED_SHA256,
    **{f"{lab}-verify-recorded": item[3] for lab, item in EXPORTS.items()},
}
DASHBOARD_STEPS = ("telemetry-dashboard", "telemetry-dashboard-verify")


def raw():
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_reads_back_from_its_mapping():
    config = load_config(PATH)

    assert config.name == "day-90-platform-release"
    assert config.to_mapping() == raw()
    assert parse_config(config.to_mapping()) == config
    assert config.fingerprint() == canonical_sha256(raw())
    assert read_config(PATH)[0] == PATH.read_bytes()
    assert config.numpy.requirement == "numpy>=1.24,<2"
    assert config.step("worker-recovery-run").fields == (
        ("loss_assessment.omitted_items", 0),
        ("loss_assessment.duplicated_committed_items", 0),
        ("loss_assessment.final_items", 20),
    )
    with pytest.raises(PlatformReleaseError, match="no step"):
        config.step("missing")


def test_the_plan_runs_each_platform_component_in_order():
    config = load_config(PATH)

    assert [step.id for step in config.steps] == [
        "paged-kv-waste",
        "paged-kv-verify",
        "prefix-cache-disaggregate",
        "prefix-cache-verify",
        "spec-theory-cost",
        "spec-theory-verify",
        "radix-cache-schedule",
        "radix-cache-verify",
        "serve-load-verify-recorded",
        "spec-decode-verify-recorded",
        "radix-serve-verify-recorded",
        "metal-paged-verify-recorded",
        "serving-recovery-run",
        "serving-recovery-verify",
        "worker-recovery-run",
        "worker-recovery-verify",
        "telemetry-metrics-export",
        "telemetry-metrics-verify",
        "telemetry-traces-export",
        "telemetry-traces-verify",
        "telemetry-dashboard",
        "telemetry-dashboard-verify",
    ]
    assert not set(SETUP_STEPS) & {step.id for step in config.steps}


def test_each_command_is_a_console_script_and_each_source_file_exists():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["scripts"]

    for step in load_config(PATH).steps:
        assert step.command in scripts, step.id
        for item in step.args:
            if item.startswith("{source}/"):
                assert (ROOT / item.removeprefix("{source}/")).is_file(), item
        argv = step.argv({"source": Path("/s"), "work": Path("/w")})
        assert all(not item.startswith("{") for item in argv)
        assert len(argv) == len(step.args)


def test_each_pinned_seal_is_the_seal_that_its_lab_pins():
    pinned = load_config(PATH).pinned_seals

    assert set(pinned) == set(PINNED_BY_LABS) | set(DASHBOARD_STEPS)
    for step, seal in PINNED_BY_LABS.items():
        assert pinned[step] == seal, step


def test_the_pinned_dashboard_seal_is_a_fresh_build(tmp_path, capsys):
    config = ROOT / "config/day-73-telemetry-traces.json"
    argv = ["dashboard", "--config", str(config), "--output-dir", str(tmp_path / "d")]

    assert telemetry_traces_cli.main(argv) == telemetry_traces_cli.EXIT_OK
    receipt = json.loads(capsys.readouterr().out)
    pinned = load_config(PATH).pinned_seals
    assert receipt["report_sha256"] == pinned["telemetry-dashboard"]
    assert pinned["telemetry-dashboard-verify"] == pinned["telemetry-dashboard"]
    assert (receipt["panels"], receipt["verified"]) == (7, True)


def test_a_step_resolves_its_roots_and_keeps_plain_words():
    step = load_config(PATH).step("serving-recovery-run")

    assert step.argv({"source": Path("/x/source"), "work": Path("/x/work")}) == [
        "run",
        "--source",
        "/x/source/data/day-19-demo-names.txt",
        "--config",
        "/x/source/config/day-70-serving-recovery.json",
        "--run-dir",
        "/x/work/serving",
    ]


def change(path, value):
    def edit(config):
        target = config
        for key in path[:-1]:
            target = target[key]
        if value is DELETE:
            del target[path[-1]]
        else:
            target[path[-1]] = value

    return edit


DELETE = object()
STEP = ("steps", 1)


def add_step(step):
    def edit(config):
        config["steps"].append(step)

    return edit


def first_step(**changes):
    item = copy.deepcopy(raw()["steps"][0])
    item.update(changes)
    return item


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        (change(("extra",), 1), "fields mismatch"),
        (change(("numpy",), DELETE), "fields mismatch"),
        (change(("schema_version",), "1"), "schema_version"),
        (change(("numpy", "requirement"), "numpy"), "version bounds"),
        (change(("numpy", "requirement"), "torch>=2"), "version bounds"),
        (change(("numpy", "index_url"), "http://pypi.org/simple"), "https"),
        (change((*STEP, "id"), "Paged"), "slug"),
        (change((*STEP, "command"), "python"), "console script"),
        (change((*STEP, "args"), []), "1 to 24"),
        (change((*STEP, "args"), ["verify", "/etc/hosts"]), "plain word"),
        (change((*STEP, "args"), ["verify", "{repo}/x.json"]), "plain word"),
        (change((*STEP, "args"), ["verify", "{work}/../x.json"]), "relative POSIX"),
        (change((*STEP, "args"), ["verify", "--config=x"]), "plain word"),
        (change((*STEP, "after"), ["later-step"]), "come later"),
        (change((*STEP, "after"), ["paged-kv-waste", "paged-kv-waste"]), "distinct"),
        (change((*STEP, "seal"), "A" * 64), "hex"),
        (change((*STEP, "fields"), {}), "1 to 8"),
        (change((*STEP, "fields"), {"Verified": True}), "dotted lowercase"),
        (change((*STEP, "fields"), {"rate": 0.5}), "boolean, integer or string"),
        (change((*STEP, "fields"), [["verified", True]]), "must be an object"),
        (change((*STEP, "same_seal_as"), "spec-theory-cost"), "in after"),
        (
            change(STEP, {**raw()["steps"][1], "seal": None}),
            "seal, fields or same_seal_as",
        ),
        (add_step(first_step()), "repeats"),
        (add_step(first_step(id="build-wheel")), "reserved"),
        (change(("steps",), []), "1 to 48"),
    ),
)
def test_a_bad_config_is_refused(edit, message):
    config = raw()
    edit(config)

    with pytest.raises(PlatformReleaseError, match=message):
        parse_config(config)


def test_a_config_file_is_read_strictly(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(PlatformReleaseError, match="duplicate JSON key"):
        load_config(path)
    path.write_text('{"schema_version": NaN}', encoding="utf-8")
    with pytest.raises(PlatformReleaseError, match="strict"):
        load_config(path)
    with pytest.raises(PlatformReleaseError):
        load_config(tmp_path / "missing.json")
