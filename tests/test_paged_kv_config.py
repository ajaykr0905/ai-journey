"""Tests of the strict loader of the declared Day 86 inputs and its cross-checks."""

import copy
import inspect
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.kernel_launch_io import canonical_json_bytes
from ai_journey.paged_kv_blocks import PagedKVError
from ai_journey.paged_kv_config import (
    GIB,
    load_config,
    parse_config,
    printed_decimal,
    read_config,
    rounds_to,
)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config/day-86-paged-kv.json"
RAW = json.loads(PATH.read_text(encoding="utf-8"))


def test_the_pinned_config_derives_the_numbers_of_the_paper():
    config = load_config(PATH)

    assert config.kv_bytes_per_token == 2 * 5120 * 40 * 2 == 819_200
    assert config.kv_bytes_per_token == 800 * 1024
    assert config.model.head_dim == 128
    assert config.model.max_request_bytes == 2048 * 819_200 == 1_677_721_600
    assert config.kv_budget_bytes == 12 * GIB == 12_884_901_888
    assert config.kv_slots == 15_728
    assert [
        (item.key, item.prompt_tokens, item.output_tokens) for item in config.workloads
    ] == [
        ("sharegpt", 161, 338),
        ("alpaca", 19, 58),
    ]
    assert config.block_sizes == (8, 16, 32)
    assert config.default_block_size.value == 16
    assert (config.synthetic_seed, config.synthetic_requests) == (86, 512)
    assert config.workload("alpaca").name == "Alpaca"
    with pytest.raises(PagedKVError, match="no workload"):
        config.workload("lmsys")


def test_the_statement_names_the_numbers_that_no_source_declares():
    # Only the default block size of 16 cites a source. The other sizes, the
    # seed, the request count and the schema version are choices of this lab.
    config = load_config(PATH)
    chosen = [size for size in config.block_sizes if size != 16]
    docstring = " ".join(inspect.getmodule(load_config).__doc__.split())

    assert config.default_block_size.value == 16 and chosen == [8, 32]
    assert "Every number" not in config.statement
    assert "Every number" not in docstring
    for words in (
        "Each value with the status declared comes from",
        "The schema_version, the block sizes 8 and 32, and the synthetic seed and "
        "request count are choices of this lab, not values from a paper.",
    ):
        assert words in config.statement
    assert "Some numbers are choices of this lab, not values from a paper." in (
        docstring
    )


def test_the_mapping_round_trips_and_equals_the_file():
    config = load_config(PATH)

    assert config.to_mapping() == RAW
    assert parse_config(config.to_mapping()) == config


def test_a_config_equals_its_canonical_json_round_trip():
    config = load_config(PATH)
    again = parse_config(json.loads(canonical_json_bytes(config.to_mapping())))

    # The file lists vllm-paper first; the parsed table is sorted by key.
    assert list(RAW["sources"]) == ["vllm-paper", "opt-paper"]
    assert [source.key for source in config.sources] == ["opt-paper", "vllm-paper"]
    assert again == config
    with pytest.raises(PagedKVError, match="sorted"):
        replace(config, sources=tuple(reversed(config.sources)))


def test_binary_units_are_the_only_reading_that_matches_the_paper():
    # 12 x 2**30 bytes hold 15,728 slots; 12 x 10**9 bytes would hold 14,648.
    assert rounds_to(Fraction(12 * GIB // 819_200, 1000), "15.7")
    assert not rounds_to(Fraction(12 * 10**9 // 819_200, 1000), "15.7")
    # One 2048-token request: 1.5625 x 2**30 bytes, 1.68 x 10**9 bytes.
    assert rounds_to(Fraction(1_677_721_600, GIB), "1.6")
    assert not rounds_to(Fraction(1_677_721_600, 10**9), "1.6")
    # The means of Figure 11 give the ratios of section 6.1.
    assert rounds_to(Fraction("161.31") / Fraction("19.31"), "8.4")
    assert rounds_to(Fraction("337.99") / Fraction("58.45"), "5.8")


@pytest.mark.parametrize("text", ["7.00", "161.31", "15.7", "0.5", "40"])
def test_printed_decimals_keep_the_digits_of_the_source(text):
    assert printed_decimal(text, "value") == Fraction(text)


@pytest.mark.parametrize("text", ["1e3", "-1", "0", "01.5", ".5", "1.", 1.5, True])
def test_printed_decimals_refuse_other_forms(text):
    with pytest.raises(PagedKVError):
        printed_decimal(text, "value")


def changed(change):
    raw = copy.deepcopy(RAW)
    change(raw)
    return raw


def model_value(name, value):
    return lambda raw: raw["model"][name].__setitem__("value", value)


def server_value(name, value):
    return lambda raw: raw["server"][name].__setitem__("value", value)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (model_value("layers", True), "integer"),
        (model_value("kv_kb_per_token", 801), "KB"),
        (model_value("max_request_gb", "1.7"), "1.7"),
        (model_value("hidden_size", 5121), "divide"),
        (model_value("bytes_per_element", "2"), "integer"),
        (server_value("parameter_size_gb", 30), "fit"),
        (server_value("kv_cache_slots_thousands", "14.6"), "14.6"),
        (server_value("kv_cache_gb", 11), "15.7"),
        (
            lambda raw: raw["model"]["layers"].__setitem__("status", "measured"),
            "status",
        ),
        (lambda raw: raw["model"]["layers"].pop("where"), "fields"),
        (lambda raw: raw["model"]["layers"].__setitem__("source", "blog"), "lacks"),
        (
            lambda raw: raw["sources"].__setitem__("blog", RAW["sources"]["opt-paper"]),
            "no input",
        ),
        (
            lambda raw: raw["sources"]["opt-paper"].__setitem__(
                "url", "http://arxiv.org"
            ),
            "https",
        ),
        (
            lambda raw: raw["sources"]["opt-paper"].__setitem__("read_on", "today"),
            "date",
        ),
        (lambda raw: raw.__setitem__("extra", 1), "fields"),
        (lambda raw: raw.__setitem__("schema_version", 2), "schema_version"),
        (lambda raw: raw["workloads"].reverse(), "order"),
        (
            lambda raw: raw["workloads"][0]["mean_prompt_tokens"].__setitem__(
                "value", "1.6e2"
            ),
            "decimal",
        ),
        (lambda raw: raw["ratios"]["prompt_ratio"].__setitem__("value", "8.3"), "8.3"),
        (lambda raw: raw.__setitem__("block_sizes", [16, 8, 32]), "increasing"),
        (lambda raw: raw.__setitem__("block_sizes", [8, 32]), "default"),
        (lambda raw: raw.__setitem__("block_sizes", [0, 16]), "increasing"),
        (lambda raw: raw["synthetic"].__setitem__("seed", -1), "seed"),
        (lambda raw: raw["synthetic"].__setitem__("requests", 0), "requests"),
        (
            lambda raw: raw["references"]["batched_requests"]["values"]["alpaca"].pop(
                "vllm"
            ),
            "batched_requests",
        ),
        (
            lambda raw: raw["references"]["kv_cache_usage_percent"]["values"][
                "vllm"
            ].__setitem__("token_states", "96.30%"),
            "decimal",
        ),
        (lambda raw: raw["references"].pop("batched_requests"), "references"),
        (lambda raw: raw.__setitem__("statement", ""), "statement"),
    ],
)
def test_the_loader_refuses_each_broken_input(change, message):
    with pytest.raises(PagedKVError, match=message):
        parse_config(changed(change))


def test_read_config_refuses_bad_files(tmp_path):
    payload, config = read_config(PATH)
    assert payload == PATH.read_bytes()
    assert config == load_config(PATH)

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_bytes(b'{"name": "a", "name": "b"}')
    link = tmp_path / "link.json"
    link.symlink_to(PATH)
    large = tmp_path / "large.json"
    large.write_bytes(b" " * (64 * 1024 + 1))
    wrong = tmp_path / "list.json"
    wrong.write_bytes(b"[]")
    for path in (duplicate, link, large, wrong, tmp_path / "missing.json"):
        with pytest.raises(PagedKVError):
            load_config(path)
