"""The rebuilt samples of the recorded Day 87 report against its own statistics."""

import copy
import json

import pytest

from ai_journey.latency_tails_quantiles import LatencyTailsError, nearest_rank
from ai_journey.latency_tails_samples import METRICS, side_samples
from test_serve_load_recorded import RECORDED_REPORT_JSON


def recorded():
    return json.loads(RECORDED_REPORT_JSON)


def test_each_side_gives_one_sample_per_request_and_pass():
    report = recorded()
    found = side_samples(report)

    assert list(found) == [side["side"] for side in report["sides"]]
    for side in report["sides"]:
        count = report["mix"]["requests"] * len(side["passes"])
        for name in METRICS:
            assert len(found[side["side"]][name]) == count == 24


def test_the_samples_give_the_quartiles_and_p90_of_the_report():
    report = recorded()
    found = side_samples(report)

    for side in report["sides"]:
        for name in METRICS:
            values = found[side["side"]][name]
            stats = side[name[:-3]]
            assert min(values) == stats["min_ns"] and max(values) == stats["max_ns"]
            for p, key in (
                (25, "p25_ns"),
                (50, "median_ns"),
                (75, "p75_ns"),
                (90, "p90_ns"),
            ):
                assert nearest_rank(values, p) == stats[key], (side["side"], name, p)


def test_each_sample_carries_the_prompt_length_of_its_request():
    found = side_samples(recorded())

    for pooled in found.values():
        assert len(pooled["prompt_tokens"]) == 24
        assert pooled["prompt_tokens"][:8] == pooled["prompt_tokens"][8:16]
        assert sum(pooled["prompt_tokens"][:8]) == recorded()["mix"]["prompt_tokens"]


def test_a_tampered_report_gives_no_samples():
    report = recorded()
    report["sides"][0]["passes"][0]["tick_ns"][0] += 1

    with pytest.raises(LatencyTailsError, match="failed its check"):
        side_samples(report)


@pytest.mark.parametrize("bad", ({}, {"kind": "radix_serve"}, [], "x"))
def test_other_sources_are_refused(bad):
    with pytest.raises(LatencyTailsError):
        side_samples(copy.deepcopy(bad))
