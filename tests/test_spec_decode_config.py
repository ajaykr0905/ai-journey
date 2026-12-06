"""The Day 88 config loader accepts the pinned file and refuses bad inputs."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey.serve_load_config import ModelSpec
from ai_journey.spec_decode_config import (
    SpecDecodeError,
    load_config,
    parameter_count,
    parse_config,
    read_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/day-88-spec-decode.json"


def pinned_mapping():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def small_mapping(**load_changes):
    """Two tiny models and a mix of 4 short requests for the tests that run models."""

    data = pinned_mapping()
    data["name"] = "day-88-spec-decode-small"
    data["target"].update(
        vocab_size=32,
        block_size=24,
        embedding_dim=16,
        head_count=2,
        layer_count=2,
        feed_forward_expansion=2,
    )
    data["draft"].update(
        vocab_size=32,
        block_size=24,
        embedding_dim=8,
        head_count=2,
        layer_count=1,
        feed_forward_expansion=2,
    )
    data["requests"].update(
        count=4,
        min_prompt_tokens=6,
        max_prompt_tokens=10,
        min_unit_tokens=1,
        max_unit_tokens=3,
        min_output_tokens=4,
        max_output_tokens=10,
    )
    data["load"].update(
        draft_tokens=[2, 4],
        devices=["cpu"],
        cpu_threads=1,
        warmup=1,
        repeats=3,
        max_runtime_seconds=60,
    )
    data["load"].update(load_changes)
    return data


def small_config(**load_changes):
    return parse_config(small_mapping(**load_changes))


def test_the_pinned_config_loads_two_seeded_models_and_the_sweep():
    config = load_config(CONFIG_PATH)

    assert config.name == "day-88-spec-decode"
    assert config.load.draft_tokens == (2, 4, 8)
    assert config.load.devices == ("cpu", "mps")
    assert config.slot_tokens == 112 <= config.target.block_size
    assert config.draft.vocab_size == config.target.vocab_size
    assert parameter_count(config.target) == 3_454_464
    assert parameter_count(config.draft) == 123_840
    assert (config.ngram.prompt_lookup_min, config.ngram.prompt_lookup_max) == (1, 3)


def test_the_fingerprint_ignores_the_file_layout(tmp_path):
    reformatted = tmp_path / "config.json"
    reformatted.write_text(json.dumps(pinned_mapping(), indent=7), encoding="utf-8")

    payload, config = read_config(reformatted)

    assert payload != CONFIG_PATH.read_bytes()
    assert config.fingerprint() == load_config(CONFIG_PATH).fingerprint()
    assert config.to_mapping() == parse_config(config.to_mapping()).to_mapping()


def test_the_parameter_count_is_the_closed_form_of_the_day_87_verifier():
    spec = ModelSpec(87, 512, 128, 256, 8, 4, 4)

    assert parameter_count(spec) == 3_454_464


def edit(change):
    data = pinned_mapping()
    change(data)
    return data


def set_in(path, value):
    def change(data):
        target = data
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


def update(section, **values):
    def change(data):
        data[section].update(values)

    return change


def delete(path):
    def change(data):
        target = data
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (set_in(["extra"], 1), "fields mismatch"),
        (delete(["ngram"]), "fields mismatch"),
        (set_in(["target", "dropout"], 0.1), "target fields mismatch"),
        (set_in(["draft", "seed"], True), "draft: model seed"),
        (set_in(["schema_version"], 2), "schema_version"),
        (set_in(["schema_version"], True), "schema_version"),
        (set_in(["draft", "vocab_size"], 256), "share the vocabulary"),
        (update("draft", embedding_dim=256, layer_count=4), "fewer parameters"),
        (set_in(["draft", "block_size"], 64), "both block sizes"),
        (set_in(["requests", "max_output_tokens"], 81), "both block sizes"),
        (set_in(["requests", "max_unit_tokens"], 13), "two whole units"),
        (set_in(["requests", "min_output_tokens"], 1), "min_output_tokens"),
        (set_in(["requests", "count"], 1), "request count"),
        (set_in(["ngram", "prompt_lookup_min"], 0), "prompt_lookup_min"),
        (set_in(["ngram", "prompt_lookup_max"], 0), "prompt_lookup_max"),
        (set_in(["ngram", "prompt_lookup_max"], 9), "prompt_lookup_max"),
        (set_in(["load", "cpu_threads"], True), "cpu_threads"),
        (set_in(["load", "repeats"], 2), "repeats"),
        (set_in(["load", "warmup"], 1.0), "warmup"),
        (set_in(["load", "draft_tokens"], [4, 2]), "draft_tokens"),
        (set_in(["load", "draft_tokens"], [2, 17]), "draft_tokens"),
        (set_in(["load", "draft_tokens"], [0, 2]), "draft_tokens"),
        (set_in(["load", "draft_tokens"], "2,4,8"), "JSON array"),
        (set_in(["load", "devices"], ["mps"]), "devices"),
        (set_in(["load", "devices"], ["mps", "cpu"]), "devices"),
        (set_in(["load", "devices"], ["cpu", "cuda"]), "devices"),
        (set_in(["load", "max_runtime_seconds"], 901), "max_runtime_seconds"),
        (set_in(["statement"], "x" * 801), "statement"),
        (set_in(["name"], "Day 88"), "slug"),
    ],
)
def test_the_loader_refuses_a_broken_input(change, message):
    with pytest.raises(SpecDecodeError, match=message):
        parse_config(edit(change))


def test_a_vocabulary_smaller_than_a_prompt_of_distinct_tokens_fails():
    data = small_mapping()
    data["requests"]["max_prompt_tokens"] = 33
    data["target"]["block_size"] = data["draft"]["block_size"] = 64

    with pytest.raises(SpecDecodeError, match="distinct tokens"):
        parse_config(data)


def test_the_loader_refuses_duplicate_keys_and_a_large_file(tmp_path):
    duplicated = tmp_path / "duplicated.json"
    duplicated.write_text('{"name": "a", "name": "b"}', encoding="utf-8")
    large = tmp_path / "large.json"
    large.write_bytes(b" " * (16 * 1024 + 1))

    with pytest.raises(SpecDecodeError, match="duplicate"):
        read_config(duplicated)
    with pytest.raises(SpecDecodeError, match="16384"):
        read_config(large)


def test_the_small_config_used_by_other_tests_is_valid():
    config = small_config()

    assert config.load.draft_tokens == (2, 4)
    assert config.slot_tokens == 20 <= config.target.block_size
    assert copy.deepcopy(config) == config


def test_the_loader_does_not_import_torch():
    code = (
        "import sys; import ai_journey.spec_decode_config as module; "
        "from pathlib import Path; "
        f"module.load_config(Path({str(CONFIG_PATH)!r})); "
        "assert 'torch' not in sys.modules, 'torch was imported'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.returncode == 0, result.stderr
