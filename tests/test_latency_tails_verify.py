"""The independent verifier of the tail latency report."""

import copy
from pathlib import Path

import pytest

from ai_journey import latency_tails_report
from ai_journey.latency_tails_config import load_config, parse_config
from ai_journey.latency_tails_verify import LatencyTailsVerificationError, verify_report
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config" / "latency-tails.json")
SOURCE = (ROOT / CONFIG.source_path).read_bytes()


def report():
    return latency_tails_report.sealed_report(CONFIG, SOURCE)


def resealed(edit):
    value = copy.deepcopy(report())
    value.pop(DIGEST_FIELD)
    edit(value)
    return seal_report(value)


def test_the_report_verifies():
    summary = verify_report(report(), SOURCE, config=CONFIG)

    assert summary == {
        "report_sha256": report()[DIGEST_FIELD],
        "sides": 6,
        "tails": 72,
        "maximum": 18,
        "no_interval": 54,
    }


@pytest.mark.parametrize(
    "edit",
    (
        lambda r: r["sides"][0]["metrics"]["ttft_ns"]["percentiles"][3].update(
            value_ns=1
        ),
        lambda r: r["sides"][1]["metrics"]["e2e_ns"]["percentiles"][2].update(
            is_maximum=True
        ),
        lambda r: r["sides"][2]["metrics"]["tpot_ns"]["percentiles"][0].update(
            coverage="0.950000"
        ),
        lambda r: r["sides"][3]["metrics"]["ttft_ns"]["percentiles"][1].update(
            interval_ns=[1, 2]
        ),
        lambda r: r["plan"][0].update(with_interval=1),
        lambda r: r["sides"][0]["goodput"].update(met=24),
        lambda r: r["sides"][4]["segments"]["long"].update(ttft_p90_ns=1),
        lambda r: r["plan"].pop(),
        lambda r: r["sides"].reverse(),
        lambda r: r["evidence_boundary"].update(vllm=True),
        lambda r: r["rules"].update(percentile="linear"),
        lambda r: r["source"].update(requests_per_pass=16),
    ),
)
def test_a_resealed_change_does_not_match_the_rebuild(edit):
    with pytest.raises(LatencyTailsVerificationError, match="rebuild"):
        verify_report(resealed(edit), SOURCE, config=CONFIG)


def test_a_changed_report_without_a_new_seal_is_refused():
    value = report()
    value["plan"][0]["passes"] = 1

    with pytest.raises(LatencyTailsVerificationError, match="seal"):
        verify_report(value, SOURCE)


def test_extra_fields_are_refused():
    value = report()
    value["host"] = "laptop"

    with pytest.raises(LatencyTailsVerificationError, match="fields"):
        verify_report(value, SOURCE)


def test_the_config_binding_and_the_source_bytes_are_checked():
    other = CONFIG.to_mapping()
    other["level"] = "0.9"

    with pytest.raises(LatencyTailsVerificationError, match="another config"):
        verify_report(report(), SOURCE, config=parse_config(other))
    with pytest.raises(LatencyTailsVerificationError, match="SHA-256"):
        verify_report(report(), SOURCE.replace(b"cpu", b"CPU", 1))


def test_a_report_from_a_broken_builder_is_refused(monkeypatch):
    # The builder takes the index of its percentile from the quantile module.
    # The verifier computes its own index, so a wrong builder index shows up.
    monkeypatch.setattr(latency_tails_report, "nearest_rank_index", lambda count, p: 0)
    broken = latency_tails_report.sealed_report(CONFIG, SOURCE)
    monkeypatch.undo()

    with pytest.raises(LatencyTailsVerificationError, match="rebuild"):
        verify_report(broken, SOURCE, config=CONFIG)


def test_a_broken_interval_in_the_builder_is_refused(monkeypatch):
    real = latency_tails_report.rank_interval

    def shifted(count, p, level):
        ranks = real(count, p, level)
        return type(ranks)(count, None, None, None) if ranks.available else ranks

    monkeypatch.setattr(latency_tails_report, "rank_interval", shifted)
    broken = latency_tails_report.sealed_report(CONFIG, SOURCE)
    monkeypatch.undo()

    with pytest.raises(LatencyTailsVerificationError, match="rebuild"):
        verify_report(broken, SOURCE, config=CONFIG)
