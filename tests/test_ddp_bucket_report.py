"""A sealed Day 84 report from the tiny real readings, and its plan checks.

The readings are real gloo runs of ``tiny_config``; the load averages are
injected, so every report here is labeled synthetic.
"""

import copy

import pytest

pytest.importorskip("torch.distributed")

from ai_journey.ddp_bucket_report import (  # noqa: E402
    REPORT_DIGEST_FIELD,
    SYNTHETIC_BOUNDARY,
    SYNTHETIC_LABEL,
    build_report,
    host_environment,
)
from ai_journey.ddp_bucket_sim import DdpBucketError  # noqa: E402
from ai_journey.memory_access_report import report_digest  # noqa: E402
from test_ddp_bucket_worker import tiny_check, tiny_config, tiny_sweep  # noqa: E402


def tiny_report(check=None, launches=None, **changes):
    check = copy.deepcopy(tiny_check()) if check is None else check
    # The check records torch.__version__, which is "2.15.0+cpu" on a CPU
    # wheel, so the environment must name the same version as the check.
    arguments = {
        "load_before": [1.0, 2.0, 3.0],
        "load_after": [1.5, 2.0, 3.0],
        "environment": host_environment(check["torch_version"]),
        "measured": False,
        **changes,
    }
    return build_report(
        tiny_config(),
        check,
        copy.deepcopy(tiny_sweep()) if launches is None else launches,
        **arguments,
    )


def test_the_report_is_sealed_and_labeled_by_its_load_reader():
    report = tiny_report()
    assert report[REPORT_DIGEST_FIELD] == report_digest(report)
    assert report["label"] == SYNTHETIC_LABEL and report["measured"] is False
    assert report["boundary"] == SYNTHETIC_BOUNDARY
    assert report["config_sha256"] == tiny_config().sha256
    summary = report["summary"]
    assert summary["check_cases"] == summary["check_exact_cases"] == 3 * 2 * 2
    assert summary["ready_order_not_reverse_registration"] == ["gpt2"]
    assert summary["correctness_world_sizes"] == [1, 2]
    assert 0.0 <= summary["correctness_max_abs_error"] <= 1e-5
    assert set(summary["efficiency_at_largest"]) == {"strong", "weak"}
    assert report["environment"]["torch_threads_per_rank"] == 1
    assert "statement" in report["boundary"]


def test_derived_points_follow_from_the_raw_samples():
    report = tiny_report()
    scaling = report["scaling"]
    assert len(scaling["points"]) == 2 * 2 * 2
    launch = scaling["launches"][0]
    assert launch["world_size"] == 1
    single = next(
        point
        for point in scaling["points"]
        if (point["world_size"], point["mode"], point["bucket_cap_mb"])
        == (1, "strong", 1)
    )
    raw = launch["ranks"][0]["configurations"][0]
    assert (raw["mode"], raw["bucket_cap_mb"]) == ("strong", 1)
    steps = [
        raw["forward_ns"][index]
        + raw["backward_ns"][index]
        + raw["optimizer_ns"][index]
        for index in range(2)
    ]
    assert set(steps) <= set(
        range(single["step"]["min_ns"], single["step"]["max_ns"] + 1)
    )
    assert single["compute_spread_median_ns"] == 0
    assert single["exposed_communication_ns"] == (
        single["step"]["median_ns"] - single["compute"]["median_ns"]
    )
    for row in scaling["efficiency"]:
        if row["world_size"] == 1:
            assert row["efficiency"] == 1.0
        assert row["compute_share"] + row["communication_share"] == pytest.approx(
            1 / row["efficiency"], rel=1e-12
        )
    assert [row["world_size"] for row in scaling["allreduce_full"]] == [1, 2]


def test_a_plan_field_of_another_json_type_stops_the_report():
    """Python's == takes 0.0 and false for 0, so plan fields compare as JSON."""

    def outputs(launches):
        return [output for launch in launches for output in launch["ranks"]]

    edits = (
        lambda launches: launches[0].update(round=False),
        lambda launches: [
            output.update(torch_threads=True) for output in outputs(launches)
        ],
        lambda launches: [
            point.update(rows_per_rank=float(point["rows_per_rank"]))
            for output in outputs(launches)
            for point in output["configurations"]
        ],
        # A new record: the launch record is rank 0's record object in a run.
        lambda launches: launches[1].update(
            correctness={**launches[1]["correctness"], "steps": 2.0}
        ),
    )
    for edit in edits:
        launches = copy.deepcopy(tiny_sweep())
        edit(launches)
        with pytest.raises(DdpBucketError):
            tiny_report(launches=launches)


def test_a_reading_that_breaks_the_plan_stops_the_report():
    check = copy.deepcopy(tiny_check())
    with pytest.raises(DdpBucketError):
        tiny_report(check={**check, "world_size": 3})
    with pytest.raises(DdpBucketError):
        tiny_report(check={**check, "extra": 1})
    broken = copy.deepcopy(check)
    broken["cases"][0]["final"][0]["size_bytes"] += 4
    with pytest.raises(DdpBucketError, match="differs from the simulator"):
        tiny_report(check=broken)
    edits = (
        lambda launches: launches.reverse(),
        lambda launches: launches[0]["ranks"][0]["configurations"][0][
            "forward_ns"
        ].__setitem__(0, -1),
        lambda launches: launches[1]["ranks"][1]["configurations"][0][
            "backward_ns"
        ].pop(),
        lambda launches: launches[0].update(load_average_before=[1.0, 2.0]),
        lambda launches: launches[1]["ranks"][0]["correctness"].update(
            max_abs_error=1.0
        ),
        lambda launches: launches[2].update(correctness=launches[1]["correctness"]),
        # A timed layout that the simulator does not predict from the check.
        lambda launches: [
            point.update(bucket_bytes=[point["bucket_bytes"][0] - 4, 4])
            for output in launches[0]["ranks"]
            for point in output["configurations"]
        ],
    )
    for edit in edits:
        launches = copy.deepcopy(tiny_sweep())
        edit(launches)
        with pytest.raises(DdpBucketError):
            tiny_report(launches=launches)
    with pytest.raises(DdpBucketError):
        tiny_report(measured=1)
    with pytest.raises(DdpBucketError):
        tiny_report(load_after=[1.0, 2.0, float("nan")])
