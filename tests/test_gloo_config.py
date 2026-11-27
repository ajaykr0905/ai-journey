import json
from hashlib import sha256
from pathlib import Path

import numpy
import pytest

from ai_journey.gloo_config import (
    DECLARED_KEYS,
    GlooAllreduceError,
    expected_sha256,
    load_config,
    parse_config,
    read_config,
    ring_segments,
)
from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report_io import MAX_REPORT_BYTES

ROOT = Path(__file__).resolve().parents[1]
PINNED = ROOT / "config" / "day-83-gloo-allreduce.json"


def pinned_mapping():
    return json.loads(PINNED.read_text(encoding="utf-8"))


def mutated(path, value):
    data = pinned_mapping()
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


def test_the_pinned_config_declares_the_nccl_tests_style_sweep():
    config = load_config(PINNED)

    assert config.launch.world_sizes == (2, 4, 8)
    assert config.launch.address == "127.0.0.1"
    assert config.benchmark.sizes() == tuple(1024 * 4**k for k in range(9))
    assert config.benchmark.sizes()[-1] == 64 * 1024 * 1024
    assert (config.benchmark.dtype, config.benchmark.op) == ("float32", "sum")
    assert (config.benchmark.warmup, config.benchmark.iterations) == (5, 20)
    assert config.ring_check.reference_world_size == 2
    assert config.max_segment_bytes == 1 << 20
    assert [item.key for item in config.declared] == list(DECLARED_KEYS)
    for item in config.declared:
        assert item.status == "declared"
        assert config.to_mapping()["sources"][item.source]["url"].startswith("https://")


def test_the_mapping_round_trips_and_the_fingerprint_ignores_layout():
    payload, config = read_config(PINNED)

    assert config.to_mapping() == json.loads(payload)
    assert parse_config(config.to_mapping()) == config
    assert (
        config.fingerprint()
        == sha256(canonical_json_bytes(json.loads(payload))).hexdigest()
    )


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("extra",), 1, "fields mismatch"),
        (("launch", "address"), "0.0.0.0", "loopback interface only"),
        (("launch", "world_sizes"), [2, 2, 4], "increasing"),
        (("launch", "world_sizes"), [1, 2], "increasing"),
        (("launch", "threads_per_rank"), True, "threads_per_rank"),
        (("launch", "world_timeout_seconds"), KeyError, "fields mismatch"),
        (("benchmark", "max_bytes"), 3 * 1024 * 1024, "power of step_factor"),
        (("benchmark", "max_bytes"), 4096, "3 to 16 sizes"),
        (("benchmark", "min_bytes"), 1026, "multiple of 4"),
        (("benchmark", "dtype"), "float64", "dtype must be float32"),
        (("benchmark", "op"), "max", "op must be sum"),
        (("benchmark", "iterations"), 2, "iterations"),
        (("benchmark", "input_period"), 1 << 20, "exact in float32"),
        (("ring_check", "reference_world_size"), 16, "one of the world sizes"),
        (("ring_check", "tolerance"), 1, "tolerance"),
        (("declared", "bus_factor", "value"), "(n-1)/n", "the code applies it"),
        (("declared", "time_model", "value"), "a + b*S + c*S*S", "the code"),
        (("declared", "algorithm", "value"), "bcube", "the code applies it"),
        (("declared", "interface_variable", "value"), "NCCL_SOCKET_IFNAME", "code"),
        (("declared", "max_segment_bytes", "value"), 1022, "multiple of 4"),
        (("declared", "algorithm", "status"), "measured", "must be declared"),
        (("declared", "algorithm", "source"), "nowhere", "sources the table lacks"),
        (("sources", "pytorch-distributed", "url"), "http://x.test/", "https"),
        (("sources", "pytorch-distributed", "read_on"), "27 Nov", "YYYY-MM-DD"),
        (("schema_version",), 2, "schema_version"),
    ],
)
def test_the_loader_refuses_every_broken_input(path, value, message):
    with pytest.raises(GlooAllreduceError, match=message):
        parse_config(mutated(path, value))


def test_the_loader_bounds_the_tensor_bytes_of_the_largest_world():
    data = mutated(("launch", "world_sizes"), [2, 16])
    data["benchmark"]["max_bytes"] = 256 * 1024 * 1024
    data["benchmark"]["min_bytes"] = 4 * 1024 * 1024

    with pytest.raises(GlooAllreduceError, match="4 GiB"):
        parse_config(data)


def test_the_loader_refuses_a_sweep_whose_report_the_writer_would_refuse():
    # The loader once took this sweep: its report of 1,920,262 bytes then
    # failed the 1 MiB writer after a full run.
    data = pinned_mapping()
    data["launch"]["world_sizes"] = [2, 3, 4, 6, 8, 10, 12, 16]
    data["benchmark"].update(
        min_bytes=4, max_bytes=128 * 1024, step_factor=2, iterations=200
    )

    with pytest.raises(GlooAllreduceError, match="the report writer accepts"):
        parse_config(data)
    data["benchmark"]["iterations"] = 20
    assert parse_config(data).report_bytes_bound() < MAX_REPORT_BYTES
    assert load_config(PINNED).report_bytes_bound() < MAX_REPORT_BYTES // 4


def test_the_file_reader_refuses_duplicates_and_symlinks(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"name": "a", "name": "b"}', encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(PINNED)

    with pytest.raises(GlooAllreduceError, match="duplicate"):
        load_config(duplicate)
    with pytest.raises(GlooAllreduceError, match="non-symlink"):
        load_config(link)


def test_the_expected_digest_hashes_the_exact_float32_sum():
    period = 251
    for world_size, elements in ((2, 256), (8, (1 << 20) + 3)):
        index = numpy.arange(elements, dtype=numpy.int64)
        total = world_size * (world_size + 1) // 2
        direct = (total * (1 + index % period)).astype("<f4")
        ranks = sum(
            ((rank + 1) * (1 + index % period)).astype(numpy.float32)
            for rank in range(world_size)
        )

        assert numpy.array_equal(ranks, direct)
        assert (
            expected_sha256(world_size, elements, period)
            == sha256(direct.tobytes()).hexdigest()
        )


def test_the_ring_segments_follow_the_gloo_rule():
    assert ring_segments(1024, 2, 1 << 20) == {"segments": 4, "segment_bytes": 256}
    assert ring_segments(16 << 20, 8, 1 << 20) == {
        "segments": 16,
        "segment_bytes": 1 << 20,
    }
    assert ring_segments(64 << 20, 8, 1 << 20) == {
        "segments": 64,
        "segment_bytes": 1 << 20,
    }
    # 1025 floats over 6 segments: ceil(4100 / 6) = 684 bytes, a multiple of 4.
    assert ring_segments(4100, 3, 1 << 20) == {"segments": 6, "segment_bytes": 684}
    # 5 MiB over 4 ranks: 5 segments round up to 8, two for each rank.
    assert ring_segments(5 << 20, 4, 1 << 20) == {
        "segments": 8,
        "segment_bytes": 655360,
    }
