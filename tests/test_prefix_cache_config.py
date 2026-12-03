"""Tests of the strict Day 87 prefix cache config loader."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.prefix_cache_blocks import PrefixCacheError
from ai_journey.prefix_cache_config import load_config, parse_config, read_config

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-87-prefix-cache.json"
RAW = json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_loads_and_round_trips():
    config = load_config(PATH)

    assert config.name == "day-87-prefix-cache"
    assert config.grid.block_sizes == (16, 64)
    assert config.grid.cache_tokens == (4096, 8192, 32768)
    assert [w.name for w in config.grid.workloads] == [
        "shared-system-prompt",
        "multi-turn-chat",
        "few-shot",
    ]
    assert parse_config(config.to_mapping()) == config
    assert config.to_mapping() == RAW
    payload, again = read_config(PATH)
    assert payload == PATH.read_bytes() and again == config


def test_every_cited_page_is_https_and_the_statement_says_nothing_ran():
    config = load_config(PATH)

    assert all(source.url.startswith("https://") for source in config.sources)
    for key in ("vllm-prefix-caching-source", "vllm-kv-cache-manager"):
        assert "155488d853a0bc42df227dbfc74005b3fd488e94" in config.source(key).url
    assert [source.key for source in config.sources] == sorted(
        source.key for source in config.sources
    )
    for words in ("No tokenizer, model, vLLM server, GPU or link", "nothing is timed"):
        assert words in config.statement


def test_the_source_order_of_the_file_does_not_change_the_config():
    # Canonical JSON sorts keys, so a report holds its sources in key order.
    shuffled = copy.deepcopy(RAW)
    shuffled["sources"] = dict(reversed(list(RAW["sources"].items())))
    sorted_raw = json.loads(json.dumps(RAW, sort_keys=True))

    assert parse_config(shuffled) == load_config(PATH)
    assert parse_config(sorted_raw) == load_config(PATH)


def mutated(change):
    value = copy.deepcopy(RAW)
    change(value)
    return value


@pytest.mark.parametrize(
    ("change", "message"),
    (
        (lambda c: c.update(extra=1), "fields mismatch"),
        (lambda c: c["cache"].pop("seed"), "fields mismatch"),
        (lambda c: c["cache"]["workloads"]["few-shot"].update(x=1), "fields mismatch"),
        (lambda c: c.update(schema_version=2), "schema_version"),
        (lambda c: c["cache"].update(seed=True), "seed"),
        (lambda c: c["cache"].update(max_running=0), "max_running"),
        (lambda c: c["cache"].update(block_sizes=[64, 16]), "increasing"),
        (lambda c: c["cache"].update(cache_tokens=[4100, 8192, 32768]), "whole"),
        (lambda c: c["cache"].update(cache_tokens=[1024, 8192]), "does not fit"),
        (
            lambda c: c["cache"]["workloads"]["multi-turn-chat"].update(
                user_tokens=[20]
            ),
            r"\[low, high\]",
        ),
        (
            lambda c: c["cache"]["workloads"]["shared-system-prompt"].update(
                requests="48"
            ),
            "requests",
        ),
        (
            lambda c: c["sources"]["vllm-prefix-caching"].update(url="http://x.org"),
            "https",
        ),
        (lambda c: c["cache"]["design_sources"].pop(), "nothing cites"),
        (lambda c: c["cache"]["design_sources"].append("missing"), "lacks"),
        (lambda c: c.update(name="Day 87"), "slug"),
        (lambda c: c["cache"].update(block_sizes=16), "JSON array"),
        (lambda c: c["disaggregation"].update(math_path="fp32"), "2 bytes"),
        (lambda c: c["disaggregation"].update(decode_streams=0), "decode_streams"),
        (
            lambda c: c["disaggregation"].update(prompt_tokens=[4096, 1024]),
            "increasing token counts",
        ),
        (
            lambda c: c["disaggregation"]["references"]["devices"].update(
                file="../day-82-triton-tc.json"
            ),
            "plain .json file name",
        ),
        (
            lambda c: c["disaggregation"]["references"]["links"].update(sha256="AB"),
            "64 lowercase hex",
        ),
        (lambda c: c["disaggregation"]["references"].pop("links"), "fields mismatch"),
        (
            lambda c: c["disaggregation"]["pairs"].append(
                dict(c["disaggregation"]["pairs"][0])
            ),
            "distinct pairs",
        ),
        (lambda c: c["disaggregation"]["model_sources"].pop(), "nothing cites"),
        (lambda c: c["disaggregation"].update(pairs={}), "JSON array"),
    ),
)
def test_parse_config_refuses_each_bad_field(change, message):
    with pytest.raises(PrefixCacheError, match=message):
        parse_config(mutated(change))


def test_read_config_refuses_duplicate_keys_and_non_files(tmp_path):
    duplicate = tmp_path / "dup.json"
    duplicate.write_text('{"name": 1, "name": 2}', encoding="utf-8")

    with pytest.raises(PrefixCacheError, match="duplicate JSON key"):
        load_config(duplicate)
    with pytest.raises(PrefixCacheError, match="regular"):
        load_config(tmp_path)
    with pytest.raises(PrefixCacheError):
        load_config(tmp_path / "missing.json")
