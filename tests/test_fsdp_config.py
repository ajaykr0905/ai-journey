"""Tests of the strict loader of the declared Day 84 FSDP inputs."""

import copy
import importlib.util
import json
import re
from hashlib import sha256
from pathlib import Path

import pytest

from ai_journey.fsdp_config import (
    FAMILIES,
    STRATEGIES,
    FsdpLabError,
    load_config,
    parse_config,
    read_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "day-84-fsdp-model.json"


def raw():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_the_declared_config_loads_and_round_trips():
    payload, config = read_config(CONFIG)
    assert config.to_mapping() == json.loads(payload)
    assert config.name == "day-84-fsdp-model"
    assert [size.label for size in config.model_sizes] == ["125M", "1.3B", "7B", "70B"]
    assert config.world_sizes == (8, 16, 32, 64, 128, 256, 512, 1024)


def test_the_paper_bytes_are_two_two_and_k_twelve():
    states = load_config(CONFIG).model_states
    assert [states.bytes_per_parameter(family) for family in FAMILIES] == [2, 2, 12]
    assert dict(states.optimizer_parts) == {
        "fp32_parameters": 4,
        "momentum": 4,
        "variance": 4,
    }
    assert states.total_bytes_per_parameter == 16
    assert "K=12" in states.optimizer_states.citation.states
    assert states.optimizer_states.citation.section == "3.1"
    assert states.gigabyte_bytes.value == 10**9


def test_each_stage_shards_one_more_family_than_the_stage_before():
    config = load_config(CONFIG)
    sharded = [set(config.strategy(key).sharded) for key in STRATEGIES]
    assert sharded[0] == set()
    for before, after in zip(sharded, sharded[1:]):
        assert before < after and len(after - before) == 1
    assert [config.strategy(key).fsdp_strategy for key in STRATEGIES] == [
        "NO_SHARD",
        None,
        "SHARD_GRAD_OP",
        "FULL_SHARD",
    ]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("extra",), 1, "fields mismatch"),
        (("model_states", "parameters", "value"), True, "parameters bytes"),
        (("model_states", "optimizer_states", "parts", "variance"), 5, "add up"),
        (("strategies", 2, "sharded"), ["parameters", "optimizer_states"], "shard"),
        (("strategies", 3, "fsdp_strategy"), "SHARD_GRAD_OP", "FSDP strategy"),
        (("sources", "zero-paper", "url"), "http://example.org", "https"),
        (("model_states", "parameters", "source"), "missing-source", "lacks"),
        (("model_states", "parameters", "status"), "measured", "declared"),
        (("world_sizes",), [8, 8, 16], "increasing"),
        (("sharding", "layers", 1, "size"), 4, "width"),
        (("sharding", "value_denominator"), 100, "power of two"),
        (("sharding", "world_sizes"), [2, 8], "inside"),
        (("sharding", "alignment_bytes", "value"), 32, "torch 2.15.0"),
        (("sharding", "alignment_padding_value", "value"), 7, "torch 2.15.0"),
        (("sharding", "shard_padding_value", "value"), 0.0, "torch 2.15.0"),
        (("sources", "torch-flat-param", "installed", "version"), "2.16.0", "2.15.0"),
        (("sharding", "cases", 5, "use_orig_params"), False, "FSDP2"),
        (("fit", "rules", 2, "approach"), "TP", "fit rules"),
        (("talks", 0, "status"), "watched", "pending_learner"),
        (("paper_reference", "table_1", "rows", 0, "gigabytes", 0), ["1"], "three"),
    ],
)
def test_the_loader_refuses_a_broken_declaration(path, value, message):
    document = raw()
    target = document
    for key in path[:-1]:
        target = target[key]
    if path == ("extra",):
        document["extra"] = value
    else:
        target[path[-1]] = value
    with pytest.raises(FsdpLabError, match=message):
        parse_config(document)


def test_the_loader_refuses_a_duplicate_key_and_a_missing_field(tmp_path):
    text = CONFIG.read_text(encoding="utf-8")
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(text.replace('"name":', '"name": "x", "name":', 1))
    with pytest.raises(FsdpLabError, match="duplicate"):
        read_config(duplicate)
    document = raw()
    del document["fit"]["notes"]
    with pytest.raises(FsdpLabError, match="missing"):
        parse_config(document)


def test_a_source_needs_exactly_one_locator():
    document = raw()
    document["sources"]["zero-paper"]["installed"] = copy.deepcopy(
        document["sources"]["torch-flat-param"]["installed"]
    )
    with pytest.raises(FsdpLabError):
        parse_config(document)


def test_the_toy_model_and_cases_are_the_declared_ones():
    sharding = load_config(CONFIG).sharding
    shapes = [
        shape for layer in sharding.layers for _, shape in layer.parameter_shapes()
    ]
    assert shapes == [(3, 5), (3,), (3,), (3,), (7, 3), (7,)]
    assert sharding.element_count == 52
    assert sharding.alignment_numel == 4
    assert sharding.world_sizes == (2, 3, 4)
    assert sharding.case("fsdp1-aligned").use_orig_params is True
    with pytest.raises(FsdpLabError, match="no case"):
        sharding.case("absent")


def test_installed_sources_match_their_pinned_digests():
    """Quoted torch lines must come from the installed file that the digest pins."""

    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        pytest.skip("torch is not installed, so the installed sources cannot be read")
    import torch

    config = load_config(CONFIG)
    pinned = [source for source in config.sources if source.installed is not None]
    assert len(pinned) == 4
    if torch.__version__.split("+")[0] != pinned[0].installed.version:
        pytest.skip(f"torch {torch.__version__} is not the pinned 2.15.0")
    package = Path(spec.origin).parent.parent
    for source in pinned:
        data = (package / source.installed.path).read_bytes()
        assert sha256(data).hexdigest() == source.installed.sha256, source.key
    flat = (package / "torch/distributed/fsdp/_flat_param.py").read_text()
    assert "ALIGNMENT = 16  # bytes" in flat
    assert "_FLAT_PARAM_PADDING_VALUE = 42" in flat
    assert "shard = F.pad(shard, [0, numel_to_pad])" in flat


def _declared_quotes(value):
    """Yield the source key and the quoted words of every declared input."""

    if isinstance(value, dict):
        if value.get("status") == "declared":
            yield value["source"], value["states"]
        for item in value.values():
            yield from _declared_quotes(item)
    elif isinstance(value, list):
        for item in value:
            yield from _declared_quotes(item)


def _without_markup(text):
    """Join the lines of a source file and drop the markup that a quote leaves out."""

    text = re.sub(r"(?m)^\s*#", " ", text)
    text = re.sub(r":[a-z]+:`([^`<]*?)\s*(?:<[^>]*>)?`", r"\1", text)
    return " ".join(text.replace("`", "").split())


def test_each_torch_quote_is_in_its_installed_file():
    """Each part of a quote between two ' ... ' cut marks is in the pinned file."""

    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        pytest.skip("torch is not installed, so the installed sources cannot be read")
    import torch

    config = load_config(CONFIG)
    installed = {
        source.key: source.installed
        for source in config.sources
        if source.installed is not None
    }
    if torch.__version__.split("+")[0] != "2.15.0":
        pytest.skip(f"torch {torch.__version__} is not the pinned 2.15.0")
    package = Path(spec.origin).parent.parent
    words = {
        key: _without_markup((package / item.path).read_text(encoding="utf-8"))
        for key, item in installed.items()
    }
    quotes = [
        (key, states)
        for key, states in _declared_quotes(config.to_mapping())
        if key in installed
    ]
    assert len(quotes) >= 9
    for key, states in quotes:
        for part in states.split(" ... "):
            assert part == part.strip() and part, (key, states)
            assert " ".join(part.split()) in words[key], (key, part)
