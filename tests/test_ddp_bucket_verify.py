"""The CPU verifier accepts a genuine report and rejects each tampered field.

Each tamper is resealed, so the digest cannot be what rejects it. The last
test pins the stated limit: a report fabricated with consistent fields and
resealed still passes, because the seal is not a signature.
"""

import copy
import os
import subprocess
import sys

import pytest

pytest.importorskip("torch.distributed")

from ai_journey.ddp_bucket_report import (  # noqa: E402
    MEASUREMENT_BOUNDARY,
    MEASUREMENT_LABEL,
    NOT_RECOMPUTED,
    REPORT_DIGEST_FIELD,
)
from ai_journey.ddp_bucket_verify import (  # noqa: E402
    DdpBucketVerificationError,
    verify_report,
)
from ai_journey.memory_access_report import seal_report  # noqa: E402
from test_ddp_bucket_report import tiny_report  # noqa: E402
from test_ddp_bucket_worker import tiny_config, tiny_sweep  # noqa: E402


def reseal(report):
    return seal_report(
        {key: value for key, value in report.items() if key != REPORT_DIGEST_FIELD}
    )


def first_point(report):
    return report["scaling"]["launches"][0]["ranks"][0]["configurations"][0]


def test_a_genuine_report_verifies_with_and_without_its_config():
    report = tiny_report()
    summary = verify_report(report)
    assert summary["report_sha256"] == report[REPORT_DIGEST_FIELD]
    assert summary == verify_report(report, config=tiny_config())
    assert summary["check_exact_cases"] == 12 and summary["measured"] is False
    assert any("raw samples" in limit for limit in NOT_RECOMPUTED)


def test_the_verifier_runs_without_torch():
    code = (
        "import sys; import ai_journey.ddp_bucket_verify, ai_journey.ddp_bucket_io; "
        "import ai_journey.ddp_bucket_cli; "
        "sys.exit(1 if 'torch' in sys.modules else 0)"
    )
    assert (
        subprocess.run([sys.executable, "-c", code], env=dict(os.environ)).returncode
        == 0
    )


def _bump_sample(report):
    first_point(report)["forward_ns"][0] += 1000


def _bump_efficiency(report):
    report["scaling"]["efficiency"][1]["efficiency"] *= 1.01


def _move_bucket(report):
    report["check"]["cases"][0]["final"][0]["size_bytes"] += 4


def _flip_comparison(report):
    report["check"]["comparisons"][0]["textbook_final_matches"] ^= True


def _flip_label(report):
    report["measured"] = True


def _loosen_bound(report):
    report["config"]["correctness"]["max_abs_error"] = 1e-4


def _change_torch(report):
    report["environment"]["torch_version"] = "2.99.0"
    report["check"]["torch_version"] = "2.99.0"
    report["summary"]["torch_version"] = "2.99.0"


def _drop_source(report):
    report["simulator"]["sources"].pop()


def _negative_load(report):
    report["host_load"]["after"][0] = -1.0


def _extra_field(report):
    report["note"] = "edited"


def _missing_field(report):
    del report["step_rule"]


def _load_summary(report):
    report["scaling"]["summary"]["one_minute_load_max"] += 1.0


def _correctness_error(report):
    launch = report["scaling"]["launches"][1]
    for output in launch["ranks"]:
        output["correctness"]["max_abs_error"] = 9e-6
    launch["correctness"]["max_abs_error"] = 9e-6


# Each tamper below changes only the JSON type of a field, so Python's ==
# still finds the old and the new value equal.
def _boundary_type(report):
    report["boundary"]["gpu_used"] = 0


def _comparison_type(report):
    report["check"]["comparisons"][0]["exact"] = 1


def _summary_type(report):
    report["summary"]["measured"] = 0


def _simulator_type(report):
    report["simulator"]["default_bucket_cap_mb"] = 25.0


def _check_world_type(report):
    report["check"]["world_size"] = 2.0


def _derived_type(report):
    point = report["scaling"]["points"][0]
    point["bucket_count"] = float(point["bucket_count"])


def _threads_type(report):
    for launch in report["scaling"]["launches"]:
        for output in launch["ranks"]:
            output["torch_threads"] = True


@pytest.mark.parametrize(
    "tamper",
    [
        _bump_sample,
        _bump_efficiency,
        _move_bucket,
        _flip_comparison,
        _flip_label,
        _loosen_bound,
        _change_torch,
        _drop_source,
        _negative_load,
        _extra_field,
        _missing_field,
        _load_summary,
        _correctness_error,
        _boundary_type,
        _comparison_type,
        _summary_type,
        _simulator_type,
        _check_world_type,
        _derived_type,
        _threads_type,
    ],
)
def test_a_resealed_tamper_is_rejected(tamper):
    report = copy.deepcopy(tiny_report())
    tamper(report)
    with pytest.raises(DdpBucketVerificationError):
        verify_report(reseal(report))


def test_an_unresealed_change_and_another_config_are_rejected():
    report = copy.deepcopy(tiny_report())
    report["summary"]["check_cases"] += 1
    with pytest.raises(DdpBucketVerificationError, match="digest"):
        verify_report(report)
    loosened = copy.deepcopy(tiny_report())
    _loosen_bound(loosened)
    config = tiny_config(correctness={"max_abs_error": 1e-4})
    loosened["config_sha256"] = config.sha256
    loosened["summary"]["config_sha256"] = config.sha256
    loosened["summary"]["correctness_bound"] = 1e-4
    loosened = reseal(loosened)
    assert verify_report(loosened)["correctness_bound"] == 1e-4
    with pytest.raises(DdpBucketVerificationError, match="another config"):
        verify_report(loosened, config=tiny_config())
    with pytest.raises(DdpBucketVerificationError):
        verify_report([])


def test_a_consistent_fabrication_passes_because_the_seal_is_no_signature():
    launches = copy.deepcopy(tiny_sweep())
    launches[0]["ranks"][0]["configurations"][0]["forward_ns"][0] += 10**9
    fabricated = tiny_report(launches=launches)
    assert verify_report(fabricated)["report_sha256"] == fabricated[REPORT_DIGEST_FIELD]
    relabeled = copy.deepcopy(tiny_report())
    relabeled.update(
        measured=True, label=MEASUREMENT_LABEL, boundary=MEASUREMENT_BOUNDARY
    )
    relabeled["summary"].update(measured=True, label=MEASUREMENT_LABEL)
    assert verify_report(reseal(relabeled))["measured"] is True
    # A raw load average is checked for form only, so a valid edit passes too.
    loaded = copy.deepcopy(tiny_report())
    loaded["scaling"]["launches"][1]["load_average_before"][2] = 99.0
    assert verify_report(reseal(loaded))
