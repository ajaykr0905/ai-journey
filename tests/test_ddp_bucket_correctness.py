"""The correctness records of every rank must agree and stay within the bound.

The real records come from the tiny sweep in ``test_ddp_bucket_worker``;
these tests change one field of a record at a time.
"""

import pytest

from ai_journey.ddp_bucket_correctness import FIELDS, check_ranks_agree
from ai_journey.ddp_bucket_sim import DdpBucketError
from test_ddp_bucket_worker import tiny_config


def record(**changes):
    base = {
        "world_size": 2,
        "bucket_cap_mb": 1,
        "steps": 2,
        "global_batch": 4,
        "rows_per_rank": 2,
        "max_abs_error": 1.1920928955078125e-07,
        "max_abs_update": 0.13,
        "max_abs_parameter": 4.15,
        "initial_sha256": "a" * 64,
        "ddp_sha256": "b" * 64,
        "reference_sha256": "c" * 64,
    }
    assert set(base) == FIELDS
    return {**base, **changes}


def test_agreeing_ranks_within_the_bound_pass():
    config = tiny_config()
    assert check_ranks_agree([record(), record()], config, 2) == record()


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"ddp_sha256": "d" * 64}, "ddp_sha256"),
        ({"reference_sha256": "d" * 64}, "reference_sha256"),
        ({"initial_sha256": "d" * 64}, "initial_sha256"),
        ({"max_abs_error": 2e-07}, "equal errors"),
    ],
)
def test_a_rank_that_disagrees_is_refused(changes, message):
    with pytest.raises(DdpBucketError, match=message):
        check_ranks_agree([record(), record(**changes)], tiny_config(), 2)


@pytest.mark.parametrize(
    "first,second",
    [
        ({}, {"max_abs_update": 0.5}),
        ({}, {"max_abs_parameter": 5.0}),
        ({}, {"steps": 3}),
        ({}, {"rows_per_rank": 4}),
        ({"rows_per_rank": 4}, {"rows_per_rank": 4}),
        ({"max_abs_error": False}, {"max_abs_error": False}),
        ({"max_abs_update": "0.13"}, {"max_abs_update": "0.13"}),
        ({"max_abs_parameter": -1.0}, {"max_abs_parameter": -1.0}),
        ({"steps": 2.0}, {"steps": 2.0}),
        ({"world_size": 2.0}, {"world_size": 2.0}),
        ({"bucket_cap_mb": True}, {"bucket_cap_mb": True}),
        ({"initial_sha256": None}, {"initial_sha256": None}),
        ({"ddp_sha256": "B" * 64}, {"ddp_sha256": "B" * 64}),
    ],
)
def test_every_rank_record_follows_the_plan_and_agrees(first, second):
    """Equal references give equal update sizes, and each record holds the plan.

    The plan fields compare as JSON and the fingerprints must be SHA-256 hex,
    so a value that Python's == accepts, such as 2.0 or true, is refused too.
    """

    with pytest.raises(DdpBucketError):
        check_ranks_agree([record(**first), record(**second)], tiny_config(), 2)


def test_the_bound_and_the_plan_are_enforced():
    config = tiny_config()
    beyond = record(max_abs_error=2e-05)
    with pytest.raises(DdpBucketError, match="beyond the declared"):
        check_ranks_agree([beyond, beyond], config, 2)
    tight = tiny_config(correctness={"max_abs_error": 1e-09})
    with pytest.raises(DdpBucketError, match="beyond the declared"):
        check_ranks_agree([record(), record()], tight, 2)
    for changes in ({"steps": 3}, {"global_batch": 8}, {"bucket_cap_mb": 25}):
        with pytest.raises(DdpBucketError, match="plan"):
            check_ranks_agree([record(**changes)] * 2, config, 2)
    with pytest.raises(DdpBucketError):
        check_ranks_agree([record()], config, 2)
    with pytest.raises(DdpBucketError):
        check_ranks_agree([record(), {**record(), "extra": 1}], config, 2)
