"""The Day 87 config loader accepts the pinned file and refuses bad inputs."""

import copy
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from ai_journey.serve_load_config import (
    ServeLoadError,
    load_config,
    parse_config,
    read_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/day-87-serve-load.json"


def pinned_mapping():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def small_mapping(**load_changes):
    """A tiny model and mix that run in well under a second on a CPU."""

    data = pinned_mapping()
    data["name"] = "day-87-serve-load-small"
    data["model"].update(
        vocab_size=32,
        block_size=24,
        embedding_dim=16,
        head_count=2,
        layer_count=1,
        feed_forward_expansion=2,
    )
    data["requests"].update(
        count=6,
        min_prompt_tokens=2,
        max_prompt_tokens=8,
        min_output_tokens=2,
        max_output_tokens=6,
    )
    data["load"].update(
        batch_sizes=[1, 2, 4],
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


def test_the_pinned_config_loads_with_its_declared_prices():
    config = load_config(CONFIG_PATH)

    assert config.name == "day-87-serve-load"
    assert config.load.batch_sizes == (1, 4, 16)
    assert config.load.devices == ("cpu", "mps")
    assert config.slot_tokens == 112 <= config.model.block_size
    assert [price.key for price in config.prices] == [
        "azure-nc24ads-a100-v4",
        "azure-d16ps-v6",
    ]
    assert [price.hourly for price in config.prices] == [
        Fraction(3673, 1000),
        Fraction(562, 1000),
    ]
    assert {price.usd_per_hour.status for price in config.prices} == {"declared"}
    assert [price.gpus.value for price in config.prices] == [1, 0]


def test_the_fingerprint_ignores_the_file_layout(tmp_path):
    reformatted = tmp_path / "config.json"
    reformatted.write_text(json.dumps(pinned_mapping(), indent=7), encoding="utf-8")

    payload, config = read_config(reformatted)

    assert payload != CONFIG_PATH.read_bytes()
    assert config.fingerprint() == load_config(CONFIG_PATH).fingerprint()
    assert config.to_mapping() == parse_config(config.to_mapping()).to_mapping()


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
        (delete(["load"]), "fields mismatch"),
        (set_in(["model", "dropout"], 0.1), "model fields mismatch"),
        (set_in(["schema_version"], 2), "schema_version"),
        (set_in(["schema_version"], True), "schema_version"),
        (set_in(["load", "cpu_threads"], True), "cpu_threads"),
        (set_in(["load", "repeats"], 2), "repeats"),
        (set_in(["load", "warmup"], 1.0), "warmup"),
        (set_in(["load", "batch_sizes"], [1, 16, 4]), "batch_sizes"),
        (set_in(["load", "batch_sizes"], [1, 4, 128]), "batch_sizes"),
        (set_in(["load", "batch_sizes"], "1,4,16"), "JSON array"),
        (set_in(["load", "devices"], ["mps"]), "devices"),
        (set_in(["load", "devices"], ["mps", "cpu"]), "devices"),
        (set_in(["load", "devices"], ["cpu", "cpu"]), "devices"),
        (set_in(["load", "devices"], ["cpu", "cuda"]), "devices"),
        (set_in(["requests", "min_output_tokens"], 1), "min_output_tokens"),
        (set_in(["requests", "max_prompt_tokens"], 4), "max_prompt_tokens"),
        (set_in(["requests", "max_output_tokens"], 80), "block_size"),
        (set_in(["requests", "count"], 8), "request count"),
        (set_in(["model", "head_count"], 3), "multiple of head_count"),
        (set_in(["model", "vocab_size"], 1), "vocab_size"),
        (set_in(["prices", 0, "usd_per_hour", "value"], "3.6730"), "canonical"),
        (set_in(["prices", 0, "usd_per_hour", "value"], 3.673), "decimal"),
        (set_in(["prices", 0, "usd_per_hour", "status"], "measured"), "declared"),
        (set_in(["prices", 0, "usd_per_hour", "source"], "nowhere"), "table lacks"),
        (set_in(["prices", 1, "gpus", "value"], -1), "gpus"),
        (set_in(["prices", 1, "vcpus", "value"], 0), "vcpus"),
        (set_in(["prices", 1, "key"], "azure-nc24ads-a100-v4"), "distinct keys"),
        (set_in(["prices"], []), "prices must hold"),
        (set_in(["price_basis", "currency", "value"], "EUR"), "USD"),
        (set_in(["price_basis", "price_field", "value"], "unitPrice"), "retailPrice"),
        (
            set_in(
                ["sources", "unused-page"],
                {
                    "title": "An extra page",
                    "url": "https://example.com/",
                    "read_on": "2026-12-04",
                },
            ),
            "no declared fact cites",
        ),
        (set_in(["sources", "azure-dpsv6-sizes", "url"], "http://x.example/"), "https"),
        (set_in(["sources", "azure-dpsv6-sizes", "read_on"], "04-12-2026"), "read_on"),
        (set_in(["statement"], "x" * 601), "statement"),
        (set_in(["name"], "Day 87"), "slug"),
    ],
)
def test_the_loader_refuses_a_broken_input(change, message):
    with pytest.raises(ServeLoadError, match=message):
        parse_config(edit(change))


def test_the_loader_refuses_duplicate_keys_and_a_large_file(tmp_path):
    duplicated = tmp_path / "duplicated.json"
    duplicated.write_text('{"name": "a", "name": "b"}', encoding="utf-8")
    large = tmp_path / "large.json"
    large.write_bytes(b" " * (64 * 1024 + 1))

    with pytest.raises(ServeLoadError, match="duplicate"):
        read_config(duplicated)
    with pytest.raises(ServeLoadError, match="65536"):
        read_config(large)


def test_the_small_config_used_by_other_tests_is_valid():
    config = small_config()

    assert config.load.batch_sizes == (1, 2, 4)
    assert config.slot_tokens == 14 <= config.model.block_size
    assert copy.deepcopy(config) == config


def test_the_loader_does_not_import_torch():
    code = (
        "import sys; import ai_journey.serve_load_config as module; "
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
