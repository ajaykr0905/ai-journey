"""The strict loader of the latency tails config."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.latency_tails_config import load_config, parse_config
from ai_journey.latency_tails_quantiles import LatencyTailsError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "latency-tails.json"


def pinned_mapping():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_round_trips():
    config = load_config(CONFIG)

    assert config.to_mapping() == pinned_mapping()
    assert config.percentiles == ("50", "90", "95", "99")
    assert config.plan_percentiles == ("90", "95", "99", "99.9")
    assert (ROOT / config.source_path).is_file()


def mutated(edit):
    mapping = pinned_mapping()
    edit(mapping)
    return mapping


@pytest.mark.parametrize(
    "edit",
    (
        lambda m: m.update(extra=1),
        lambda m: m.pop("plan"),
        lambda m: m.update(schema_version=2),
        lambda m: m.update(name="Bad Name"),
        lambda m: m["source"].update(path="/etc/report.json"),
        lambda m: m["source"].update(path="../report.json"),
        lambda m: m["source"].update(sha256="ABC"),
        lambda m: m.update(metrics=["ttft_ns", "ttft_ns"]),
        lambda m: m.update(metrics=["queue_ns"]),
        lambda m: m.update(percentiles=["99", "95"]),
        lambda m: m.update(percentiles=["100"]),
        lambda m: m.update(percentiles=[99]),
        lambda m: m.update(percentiles=["1e2"]),
        lambda m: m.update(level="1"),
        lambda m: m.update(level=0.95),
        lambda m: m["slo"].update(ttft_ns=0),
        lambda m: m["slo"].update(tpot_ns="150000"),
        lambda m: m["slo"].update(states=""),
        lambda m: m["slo"].pop("states"),
        lambda m: m["plan"].update(levels=[]),
        lambda m: m["plan"].update(extra=[]),
    ),
)
def test_bad_fields_are_refused(edit):
    with pytest.raises(LatencyTailsError):
        parse_config(mutated(edit))


def test_duplicate_keys_and_large_files_are_refused(tmp_path):
    duplicate = tmp_path / "dup.json"
    duplicate.write_text('{"name": "a", "name": "b"}', encoding="utf-8")
    large = tmp_path / "large.json"
    large.write_bytes(b" " * (64 * 1024 + 1))
    for path in (duplicate, large, tmp_path / "missing.json"):
        with pytest.raises(LatencyTailsError):
            load_config(path)


def test_a_symlinked_config_is_refused(tmp_path):
    link = tmp_path / "link.json"
    link.symlink_to(CONFIG)

    with pytest.raises(LatencyTailsError):
        load_config(link)


def test_the_digest_changes_with_the_content():
    other = copy.deepcopy(pinned_mapping())
    other["level"] = "0.9"

    assert parse_config(other).config_sha256 != load_config(CONFIG).config_sha256
