"""Tamper tests of the Day 83 verifier on SYNTHETIC reports.

Each case changes one field of a sealed synthetic report, seals it again
and expects the verifier to name the broken section. A changed field that
is not sealed again fails on the digest first.
"""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey.gloo_config import parse_config
from ai_journey.gloo_verify import GlooVerificationError, verify_report
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from test_gloo_report import small_config, small_mapping, synthetic_report

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sealed():
    return synthetic_report()


def reseal(report):
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    return seal_report(unsigned)


def edited(report, change):
    copied = copy.deepcopy(report)
    change(copied)
    return reseal(copied)


def size_of(report, world=1, size=2):
    return report["worlds"][world]["sizes"][size]


def set_size(key, value, world=1, size=2):
    def change(report):
        size_of(report, world, size)[key] = value

    return change


def test_a_synthetic_report_verifies_and_returns_its_summary(sealed):
    summary = verify_report(sealed, config=small_config())

    assert summary["report_sha256"] == sealed[DIGEST_FIELD]
    assert summary["measured"] is False
    assert summary["world_sizes"] == [2, 4, 8]
    assert summary["timed_samples"] == 280


def test_an_edit_that_is_not_sealed_again_fails_on_the_digest(sealed):
    copied = copy.deepcopy(sealed)
    copied["summary"]["timed_samples"] += 1

    with pytest.raises(GlooVerificationError, match="digest"):
        verify_report(copied)


def bump_sample(report):
    size_of(report)["rank_samples_ns"][3][0] += 10**9


def first_rank_digest(report):
    size_of(report)["correctness"]["output_sha256"][0] = "0" * 64


def move_fit(report):
    report["worlds"][0]["fit"]["intercept_ns"] *= 1.001


def flip_agreement(report):
    row = report["ring"]["worlds"][2]
    row["agrees"] = not row["agrees"]


def claim_nccl(report):
    report["evidence_boundary"]["nccl_used"] = True


def claim_measurement(report):
    report["measured"] = True


def drop_world(report):
    report["worlds"].pop()


def more_iterations(report):
    report["config"]["benchmark"]["iterations"] = 5


def rename_host(report):
    report["environment"]["platform_system"] = "host name"


def negative_load(report):
    report["worlds"][0]["host_load"]["before"][0] = -1.0


def bool_sample(report):
    size_of(report)["rank_samples_ns"][0][0] = True


def extra_field(report):
    report["note"] = "x"


def soften_cannot_say(report):
    report["fit"]["cannot_say"].pop()


def widen_scope(report):
    report["verification"]["cannot_recompute"].pop()


def other_interface(report):
    report["worlds"][0]["gloo_settings"]["interface"] = "en0"


def keep_transport(report):
    report["worlds"][0]["gloo_settings"]["removed"] = ["TORCH_GLOO_LAZY_INIT"]


def late_world(report):
    report["worlds"][0]["elapsed_ns"] = 601 * 10**9


def tolerance(report):
    report["ring"]["tolerance"] = 0.5


def huge_start(report):
    report["worlds"][1]["ranks"][3]["init_ns"] = 10**30


def huge_log(report):
    report["worlds"][0]["ranks"][0]["log_bytes"] = 10**30


def short_world(report):
    report["worlds"][2]["elapsed_ns"] = 1000


def short_run(report):
    report["run"]["elapsed_ns"] = report["worlds"][0]["elapsed_ns"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (bump_sample, "iteration_max_ns does not match"),
        (set_size("timing", {"count": 4}), "timing does not match"),
        (set_size("busbw_gb_per_second", 1.0), "busbw_gb_per_second does not match"),
        (set_size("algbw_range_gb_per_second", [1.0, 2.0]), "algbw_range"),
        (set_size("rank_median_ns", [1, 2, 3, 4]), "rank_median_ns does not match"),
        (set_size("gloo_ring_model", {"segments": 4}), "gloo_ring_model"),
        (first_rank_digest, "correctness does not match"),
        (
            set_size(
                "correctness",
                {
                    "expected_sha256": "0" * 64,
                    "output_sha256": ["0" * 64] * 4,
                    "checked_results": 20,
                    "mismatched_results": 0,
                    "mismatched_elements": 0,
                },
            ),
            "correctness does not match",
        ),
        (move_fit, "world 2 fit does not match"),
        (flip_agreement, "the ring comparison does not match"),
        (tolerance, "the ring comparison does not match"),
        (claim_nccl, "boundary and runner of a synthetic report"),
        (claim_measurement, "boundary and runner of a measurement"),
        (drop_world, "one world for each declared world size"),
        (more_iterations, "config_sha256"),
        (rename_host, "platform_system must be a short token"),
        (negative_load, "two triples of load averages"),
        (bool_sample, "positive integers"),
        (extra_field, "fields do not match"),
        (soften_cannot_say, "the fit texts does not match"),
        (widen_scope, "the verification scope does not match"),
        (other_interface, "interface must be loopback"),
        (keep_transport, "gloo_settings does not match"),
        (late_world, "within the run budget"),
        (huge_start, "timed samples of rank 3 sum to more than"),
        (huge_log, "ranks must list each rank"),
        (short_world, "timed samples of rank 0 sum to more than"),
        (short_run, "worlds sum to more than the elapsed time of the run"),
    ],
)
def test_every_tampered_section_is_refused(sealed, change, message):
    with pytest.raises(GlooVerificationError, match=message):
        verify_report(edited(sealed, change))


def test_a_report_with_its_config_digest_rebuilt_still_fails_on_the_samples(sealed):
    def change(report):
        report["config"]["benchmark"]["iterations"] = 5
        report["config_sha256"] = parse_config(report["config"]).fingerprint()

    with pytest.raises(GlooVerificationError, match="5 positive integers"):
        verify_report(edited(sealed, change))


def test_a_report_of_another_config_is_refused(sealed):
    other = parse_config(small_mapping(iterations=5))

    with pytest.raises(GlooVerificationError, match="the given config"):
        verify_report(sealed, config=other)


def test_the_verifier_runs_where_torch_cannot_be_imported(sealed, tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(sealed), encoding="utf-8")
    script = (
        "import json, sys\n"
        "sys.modules['torch'] = None\n"
        "from ai_journey.gloo_verify import verify_report\n"
        f"print(verify_report(json.load(open({str(path)!r})))['report_sha256'])\n"
    )
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )

    assert completed.stdout.strip() == sealed[DIGEST_FIELD]
