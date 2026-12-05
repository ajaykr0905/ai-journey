"""Tests of the declared-mean and seeded synthetic request lengths."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from ai_journey import paged_kv_workload
from ai_journey.paged_kv_blocks import PagedKVError
from ai_journey.paged_kv_config import load_config
from ai_journey.paged_kv_workload import (
    LengthSet,
    RequestShape,
    length_sets,
    mean_set,
    scheduler_requests,
    synthetic_set,
    uniform_draws,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config/day-86-paged-kv.json")


def test_the_stream_is_sha256_words_with_rejection():
    digest = sha256(b"day86:label:7:0").digest()
    first = int.from_bytes(digest[:8], "big")

    # A span of 2**31 divides 2**64, so the first word is kept.
    assert uniform_draws("label", 7, 0, (1 << 31) - 1, 1) == (first % (1 << 31),)
    assert uniform_draws("label", 7, 5, 5, 3) == (5, 5, 5)
    assert uniform_draws("label", 7, 1, 321, 4) != uniform_draws("label", 8, 1, 321, 4)


def test_a_word_at_or_above_the_limit_is_refused(monkeypatch):
    words = iter([(1 << 64) - 1, (1 << 64) - 3, 10, 11])
    monkeypatch.setattr(paged_kv_workload, "_words", lambda label, seed: words)

    # The span 3 gives limit 2**64 - 1, so 2**64 - 1 is refused and the others kept.
    assert uniform_draws("x", 0, 1, 3, 3) == (
        1 + ((1 << 64) - 3) % 3,
        1 + 10 % 3,
        1 + 11 % 3,
    )


def test_the_draws_cover_their_range_evenly():
    values = uniform_draws("even", 1, 1, 10, 20_000)
    counts = Counter(values)

    assert set(counts) == set(range(1, 11))
    # Each count is within 5 standard deviations of 2000 (sd = sqrt(1800) < 43).
    assert all(abs(count - 2000) < 215 for count in counts.values())


def test_the_mean_sets_repeat_the_rounded_declared_means():
    sets = {item.key: item for item in length_sets(CONFIG)}

    assert list(sets) == [
        "sharegpt-mean",
        "sharegpt-synthetic",
        "alpaca-mean",
        "alpaca-synthetic",
    ]
    assert set(sets["sharegpt-mean"].shapes) == {RequestShape(161, 338)}
    assert set(sets["alpaca-mean"].shapes) == {RequestShape(19, 58)}
    assert all(len(item.shapes) == 512 for item in sets.values())


def test_the_synthetic_sets_stay_in_range_and_near_the_declared_means():
    sets = {item.key: item for item in length_sets(CONFIG)}
    for key, prompt, output in (
        ("sharegpt-synthetic", 161, 338),
        ("alpaca-synthetic", 19, 58),
    ):
        shapes = sets[key].shapes
        prompts = [shape.prompt_tokens for shape in shapes]
        outputs = [shape.output_tokens for shape in shapes]
        assert min(prompts) >= 1 and max(prompts) <= 2 * prompt - 1
        assert min(outputs) >= 1 and max(outputs) <= 2 * output - 1
        assert max(shape.final_tokens for shape in shapes) <= 2048
        # Within 4 standard errors of the uniform mean (sd = span / sqrt(12)).
        for values, mean in ((prompts, prompt), (outputs, output)):
            error = (2 * mean - 1) / 12**0.5 / len(values) ** 0.5
            assert abs(sum(values) / len(values) - mean) < 4 * error


def test_the_pinned_synthetic_lengths_do_not_drift():
    mapping = synthetic_set(CONFIG.workload("sharegpt"), 86, 512, 2048).to_mapping()

    assert uniform_draws("sharegpt:prompt", 86, 1, 321, 8) == (
        111,
        310,
        50,
        68,
        192,
        283,
        114,
        205,
    )
    assert mapping["prompt_tokens"]["mean"] == {
        "numerator": 87055,
        "denominator": 512,
        "decimal": "170.029297",
    }
    assert mapping["final_tokens"]["max"] == 968
    pairs = [
        [shape.prompt_tokens, shape.output_tokens]
        for shape in synthetic_set(CONFIG.workload("sharegpt"), 86, 512, 2048).shapes
    ]
    assert (
        mapping["lengths_sha256"]
        == sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    )


def test_scheduler_requests_hold_one_distinct_id_per_slot():
    shapes = (RequestShape(3, 2), RequestShape(1, 4))
    requests = scheduler_requests(shapes, (0, 2))

    assert [request.name for request in requests] == ["r0", "r1"]
    assert requests[0].prompt == (0, 1, 2) and requests[0].outputs == ((3, 4),)
    assert requests[1].prompt == (4096,) and requests[1].outputs == (
        (4097, 4098, 4099, 4100),
    )
    assert requests[1].arrival == 2
    ids = [
        token for request in requests for token in request.prompt + request.outputs[0]
    ]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "call",
    [
        lambda: uniform_draws("x", 0, 5, 4, 1),
        lambda: uniform_draws("x", 0, 1, 4, 0),
        lambda: uniform_draws("x", -1, 1, 4, 1),
        lambda: uniform_draws("é", 0, 1, 4, 1),
        lambda: uniform_draws("x", True, 1, 4, 1),
        lambda: RequestShape(0, 1),
        lambda: RequestShape(1, True),
        lambda: LengthSet("a", "b", "median", (RequestShape(1, 1),)),
        lambda: LengthSet("a", "b", "mean", ()),
        lambda: mean_set(CONFIG.workload("alpaca"), 0),
        lambda: synthetic_set(CONFIG.workload("sharegpt"), 1, 4, 900),
        lambda: scheduler_requests(()),
        lambda: scheduler_requests((RequestShape(1, 1),), (0, 1)),
        lambda: scheduler_requests((RequestShape(4000, 97),)),
    ],
)
def test_bad_inputs_are_refused(call):
    with pytest.raises(PagedKVError):
        call()


def test_length_sets_refuse_other_types():
    with pytest.raises(TypeError):
        length_sets({"name": "day-86-paged-kv"})
