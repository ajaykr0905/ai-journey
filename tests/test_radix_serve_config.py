"""The Day 89 config loader accepts the pinned file and refuses bad inputs."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.radix_serve_config import (
    MODES,
    WORKLOAD_NAMES,
    RadixServeError,
    load_config,
    parse_config,
    read_config,
    request_count,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/day-89-radix-serve.json"


def pinned_mapping():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def small_mapping(**load_changes):
    """A tiny model and four tiny workloads that run in about a second on a CPU."""

    data = pinned_mapping()
    data["name"] = "day-89-radix-serve-small"
    data["model"].update(
        vocab_size=64,
        block_size=32,
        embedding_dim=32,
        head_count=4,
        layer_count=2,
        feed_forward_expansion=2,
    )
    data["workloads"].update(
        {
            "shared-system-prompt": {
                "requests": 4,
                "system_tokens": 12,
                "user_tokens": [2, 4],
                "output_tokens": [2, 3],
            },
            "multi-turn-chat": {
                "conversations": 2,
                "turns": 2,
                "first_user_tokens": [3, 5],
                "user_tokens": [2, 3],
                "output_tokens": [2, 3],
            },
            "few-shot": {
                "requests": 4,
                "templates": 2,
                "instruction_tokens": 3,
                "examples": 2,
                "example_tokens": [2, 3],
                "query_tokens": [2, 3],
                "output_tokens": [2, 3],
            },
            "control": {
                "requests": 4,
                "prompt_tokens": [4, 10],
                "output_tokens": [2, 3],
            },
        }
    )
    data["cache"]["capacity_tokens"] = 24
    data["load"].update(
        batch_sizes=[1, 2],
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


def test_the_pinned_config_loads_with_its_sweep_and_tree():
    config = load_config(CONFIG_PATH)

    assert config.name == "day-89-radix-serve"
    assert config.load.batch_sizes == (1, 4, 8)
    assert config.load.devices == ("cpu", "mps")
    assert config.load.warmup == 1 and config.load.repeats == 7
    assert config.cache.capacity_tokens == 512
    assert config.slot_tokens == 200 <= config.model.block_size
    assert [item.name for item in config.workloads.workloads] == list(WORKLOAD_NAMES)
    assert [request_count(item) for item in config.workloads.workloads] == [24] * 4
    assert MODES == ("no-reuse", "reuse-fcfs", "reuse-lpm")


def test_the_fingerprint_ignores_the_file_layout():
    data = pinned_mapping()
    reordered = json.loads(json.dumps(data, sort_keys=True))

    assert parse_config(reordered).fingerprint() == parse_config(data).fingerprint()
    assert parse_config(data).to_mapping() == data


def test_the_small_config_fits_its_tree_and_context():
    config = small_config()

    assert config.slot_tokens == 19
    assert config.cache.capacity_tokens == 24
    assert config.load.batch_sizes == (1, 2)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("model", "seed"), True),
        (("workloads", "seed"), -1),
        (("workloads", "shared-system-prompt", "requests"), 0),
        (("workloads", "few-shot", "output_tokens"), [1, 3]),
        (("workloads", "control", "output_tokens"), [1, 2]),
        (("workloads", "control", "prompt_tokens"), [4]),
        (("workloads", "control", "prompt_tokens"), {"low": 4, "high": 9}),
        (("workloads", "multi-turn-chat", "turns"), 0),
        (("cache", "capacity_tokens"), 18),
        (("cache", "capacity_tokens"), 1.5),
        (("load", "batch_sizes"), [1, 2, 5]),
        (("load", "batch_sizes"), [2, 1]),
        (("load", "warmup"), 0),
        (("load", "devices"), ["mps"]),
        (("load", "devices"), "cpu"),
        (("model", "block_size"), 18),
        (("schema_version",), 2),
        (("name",), "Day 89"),
    ],
)
def test_the_loader_refuses_a_bad_value(path, value):
    data = small_mapping()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    with pytest.raises(RadixServeError):
        parse_config(data)


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("model",),
        ("workloads",),
        ("workloads", "shared-system-prompt"),
        ("workloads", "multi-turn-chat"),
        ("workloads", "few-shot"),
        ("workloads", "control"),
        ("cache",),
        ("load",),
    ],
)
def test_the_loader_refuses_an_unknown_or_missing_field(path):
    extra = small_mapping()
    target = extra
    for key in path:
        target = target[key]
    target["unknown"] = 1
    missing = small_mapping()
    target = missing
    for key in path:
        target = target[key]
    target.pop(sorted(target)[0])

    with pytest.raises(RadixServeError, match="fields mismatch"):
        parse_config(extra)
    with pytest.raises(RadixServeError):
        parse_config(missing)


def test_the_control_needs_a_first_token_for_each_request():
    data = small_mapping()
    data["model"]["vocab_size"] = 3

    with pytest.raises(RadixServeError, match="first token"):
        parse_config(data)


def test_a_batch_size_must_fit_the_smallest_workload():
    data = small_mapping(batch_sizes=[1, 4])
    data["workloads"]["multi-turn-chat"]["turns"] = 1
    assert data["workloads"]["multi-turn-chat"]["conversations"] == 2

    with pytest.raises(RadixServeError, match="batch size"):
        parse_config(data)


def test_the_reader_refuses_duplicate_keys_and_reads_the_bytes(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(small_mapping()), encoding="utf-8")
    payload, config = read_config(path)

    assert payload == path.read_bytes()
    assert config.name == "day-89-radix-serve-small"
    path.write_text('{"name": "a", "name": "b"}', encoding="utf-8")
    with pytest.raises(RadixServeError):
        read_config(path)


def test_the_parser_does_not_change_its_input():
    data = small_mapping()
    before = copy.deepcopy(data)

    parse_config(data)

    assert data == before
