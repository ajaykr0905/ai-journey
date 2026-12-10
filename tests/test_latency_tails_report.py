"""The sealed tail report of the recorded Day 87 run."""

import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest

from ai_journey.latency_tails_config import load_config, parse_config
from ai_journey.latency_tails_quantiles import LatencyTailsError
from ai_journey.latency_tails_report import (
    build_report,
    decimal_text,
    sealed_report,
    summary_lines,
)
from ai_journey.memory_access_report import DIGEST_FIELD, report_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config" / "latency-tails.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()
SEAL = "fe59ace3705e75484c23481c6d23ec804d1c130b69da62c7420d5c5f2359cff4"


def report():
    return sealed_report(CONFIG, SOURCE)


def test_the_report_has_the_pinned_seal():
    sealed = report()

    assert sealed[DIGEST_FIELD] == SEAL == report_digest(sealed)
    assert sealed["source"]["report_sha256"] == json.loads(SOURCE)[DIGEST_FIELD]


def test_each_side_has_24_samples_and_a_p99_that_is_the_maximum():
    sealed = report()

    assert [side["side"] for side in sealed["sides"]] == [
        f"{device}-batch-{size}" for device in ("cpu", "mps") for size in (1, 2, 4)
    ]
    for side in sealed["sides"]:
        for metric in side["metrics"].values():
            rows = {row["percentile"]: row for row in metric["percentiles"]}
            assert metric["count"] == 24
            assert (
                rows["99"]["is_maximum"] and rows["99"]["value_ns"] == metric["max_ns"]
            )
            assert not rows["95"]["is_maximum"]
            assert rows["50"]["interval_ns"] is not None
            assert all(rows[p]["interval_ns"] is None for p in ("90", "95", "99"))


def test_one_row_by_hand():
    side = report()["sides"][0]
    ttft = side["metrics"]["ttft_ns"]["percentiles"]

    assert side["side"] == "cpu-batch-1"
    assert ttft[0] == {
        "percentile": "50",
        "value_ns": 180625,
        "linear_ns": "182687.500",
        "is_maximum": False,
        "interval_ns": ttft[0]["interval_ns"],
        "coverage": "0.977344",
    }
    low, high = ttft[0]["interval_ns"]
    assert low <= 180625 <= high


def test_the_linear_p99_is_below_the_maximum_of_each_side():
    # Interpolation never returns the largest of 24 samples for p99, so the
    # two rules differ most where the sample is thinnest.
    for side in report()["sides"]:
        for metric in side["metrics"].values():
            p99 = metric["percentiles"][-1]
            assert p99["percentile"] == "99" and p99["is_maximum"]
            assert float(p99["linear_ns"]) <= metric["max_ns"]
    first = report()["sides"][0]["metrics"]["ttft_ns"]["percentiles"][-1]
    assert (first["value_ns"], first["linear_ns"]) == (342875, "320871.820")


def test_goodput_at_the_declared_targets():
    sealed = report()
    found = {side["side"]: side["goodput"] for side in sealed["sides"]}

    assert sealed["config"]["slo"]["ttft_ns"] == 250000
    assert sealed["config"]["slo"]["tpot_ns"] == 150000
    assert [found[f"cpu-batch-{size}"]["met"] for size in (1, 2, 4)] == [18, 9, 0]
    assert all(found[f"mps-batch-{size}"]["met"] == 0 for size in (1, 2, 4))
    assert found["cpu-batch-1"] == {"met": 18, "requests": 24, "fraction": "0.750000"}


def test_ttft_split_by_prompt_length():
    sides = {side["side"]: side["segments"] for side in report()["sides"]}

    assert all(seg["split_tokens"] == 8 for seg in sides.values())
    assert all(
        seg["short"]["count"] == seg["long"]["count"] == 12 for seg in sides.values()
    )
    # On the CPU, the long half has the higher median TTFT at each batch size.
    for size in (1, 2, 4):
        seg = sides[f"cpu-batch-{size}"]
        assert seg["long"]["ttft_p50_ns"] > seg["short"]["ttft_p50_ns"]
    # On the Apple GPU at batch size 2, it does not, so the split shows no rule.
    seg = sides["mps-batch-2"]
    assert seg["long"]["ttft_p50_ns"] < seg["short"]["ttft_p50_ns"]


def test_the_summary_lines():
    lines = summary_lines(report())

    assert len(lines) == 6 * 3 + 2
    assert lines[0].startswith(
        "tails side=cpu-batch-1 metric=ttft_ns n=24 p50=180625:ok"
    )
    assert (
        lines[-2] == "plan p99 level=0.95 below_maximum=100 with_interval=368 passes=46"
    )
    assert lines[-1] == (
        f"latency_tails={SEAL} tails=72 maximum=18 no_interval=54 new_measurement=false"
    )


def test_a_source_with_other_bytes_is_refused():
    with pytest.raises(LatencyTailsError, match="SHA-256"):
        build_report(CONFIG, SOURCE + b" ")


def test_a_matching_digest_of_a_non_object_is_refused():
    mapping = CONFIG.to_mapping()
    payload = b"[]"
    mapping["source"]["sha256"] = sha256(payload).hexdigest()
    with pytest.raises(LatencyTailsError, match="JSON object"):
        build_report(parse_config(mapping), payload)


@pytest.mark.parametrize(
    ("value", "text"),
    (((1, 3), "0.333333"), ((2, 3), "0.666667"), ((1, 1), "1.000000")),
)
def test_decimal_text_rounds_half_up(value, text):
    assert decimal_text(Fraction(*value)) == text
