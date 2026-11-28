"""The declared Day 84 config loads strictly and refuses every loose field."""

import copy
import json
from pathlib import Path

import pytest

from ai_journey.ddp_bucket_config import (
    MAX_PLANNED_SAMPLES,
    MAX_RUN_SECONDS,
    config_from_mapping,
    load_config,
    planned_samples,
)
from ai_journey.ddp_bucket_models import parameter_specs
from ai_journey.ddp_bucket_sim import MIB, DdpBucketError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/day-84-ddp-bucketing.json"


def shipped():
    return json.loads(CONFIG.read_text())


def test_the_shipped_config_declares_the_planned_sweep():
    config = load_config(CONFIG)
    assert config.check.bucket_caps_mb == (None, 1, 5, 25, 100)
    assert config.scaling.world_sizes == (1, 2, 4)
    assert config.scaling.bucket_caps_mb == (1, 5, 25, 100)
    assert config.correctness.max_abs_error == 1e-5
    assert config.check.max_runtime_seconds + config.scaling.max_runtime_seconds <= (
        MAX_RUN_SECONDS
    )
    gradient_bytes = sum(spec.nbytes for spec in parameter_specs("gpt2", config.model))
    # The model must span the caps: more than 25 MiB, less than 100 MiB.
    assert 25 * MIB < gradient_bytes < 100 * MIB
    assert config_from_mapping(config.to_mapping()) == config
    assert config_from_mapping(shipped()).sha256 == config.sha256
    # The pinned run recorded 11592 raw samples, as this count predicts.
    assert planned_samples(config) == 11592 <= MAX_PLANNED_SAMPLES


@pytest.mark.parametrize(
    "path,value",
    [
        (("extra",), 1),
        (("schema_version",), 2),
        (("schema_version",), True),
        (("seed",), -1),
        (("seed",), 1.0),
        (("model", "head_count"), 5),
        (("model", "residual_dropout"), 0.1),
        (("check", "world_size"), 1),
        (("check", "bucket_caps_mb"), [1, 5]),
        (("check", "bucket_caps_mb"), [None, None, 5]),
        (("check", "bucket_caps_mb"), [None, 5, 1]),
        (("check", "iterations"), 2),
        (("scaling", "world_sizes"), [2, 4]),
        (("scaling", "world_sizes"), [1, 1, 2]),
        (("scaling", "world_sizes"), [1, 2, 8]),
        (("scaling", "bucket_caps_mb"), [None, 1]),
        (("scaling", "bucket_caps_mb"), [1, True]),
        (("scaling", "bucket_caps_mb"), [0, 1]),
        (("scaling", "strong_global_batch"), 18),
        (("scaling", "sequence_length"), 33),
        (("scaling", "learning_rate"), 1),
        (("scaling", "learning_rate"), float("nan")),
        (("scaling", "warmup_steps"), 2),
        (("scaling", "max_runtime_seconds"), 700),
        (("correctness", "global_batch"), 6),
        (("correctness", "world_sizes"), [1, 3]),
        (("model", "layer_count"), 9),
        (("model", "embedding_dim"), 1536),
        (("check", "bucket_caps_mb"), [None, *range(1, 9)]),
        (("scaling", "bucket_caps_mb"), list(range(1, 10))),
        (("scaling", "timed_steps"), 200),
        (("correctness", "max_abs_error"), 0.0),
        (("correctness", "max_abs_error"), 1),
    ],
)
def test_a_loose_field_is_refused(path, value):
    payload = copy.deepcopy(shipped())
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(DdpBucketError):
        config_from_mapping(payload)


def test_a_missing_section_or_field_is_refused(tmp_path):
    for section in ("check", "scaling", "correctness", "model"):
        payload = shipped()
        del payload[section]
        with pytest.raises(DdpBucketError):
            config_from_mapping(payload)
    payload = shipped()
    del payload["scaling"]["rounds"]
    with pytest.raises(DdpBucketError):
        config_from_mapping(payload)
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"seed": 1, "seed": 2}')
    with pytest.raises(DdpBucketError):
        load_config(duplicate)
    link = tmp_path / "link.json"
    link.symlink_to(CONFIG)
    with pytest.raises(DdpBucketError):
        load_config(link)
