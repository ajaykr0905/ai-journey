"""The Day 84 bucket simulator against worked examples and torch's own rules.

The worked examples are computed by hand from the byte sizes. The property
test feeds random parameter lists to ``dist._compute_bucket_assignment_by_size``,
the C++ function that DDP calls, and requires the same buckets. The capacity
test reads ``_BucketCapacityConfig`` from the installed torch.
"""

import random

import pytest

from ai_journey.ddp_bucket_models import (
    MLP_WIDTHS,
    MODEL_NAMES,
    build_model,
    parameter_specs,
)
from ai_journey.ddp_bucket_sim import (
    DEFAULT_FIRST_BUCKET_BYTES,
    DTYPE_BYTES,
    MIB,
    NO_SIZE_LIMIT,
    CapacityConfig,
    DdpBucketError,
    ParameterSpec,
    assign_by_size,
    construction_limits,
    parameter_from_mapping,
    rebuild_limits,
    reverse_registration,
    same_json,
    simulate,
)
from ai_journey.gpt2_config import GPT2Config
from ai_journey.gpt2_model import expected_gpt2_parameter_count

SMALL_GPT2 = GPT2Config(
    vocab_size=64,
    context_length=8,
    embedding_dim=32,
    head_count=2,
    layer_count=2,
    embedding_dropout=0.0,
    attention_dropout=0.0,
    residual_dropout=0.0,
)


def layout(buckets):
    return [list(bucket.parameters) for bucket in buckets]


def test_capacity_follows_the_default_and_explicit_cap_rule():
    default = CapacityConfig(None)
    assert default.bucket_bytes_cap == 25 * MIB
    assert default.first_bucket_bytes_cap == DEFAULT_FIRST_BUCKET_BYTES == MIB
    assert default.small_first_bucket
    explicit = CapacityConfig(25)
    assert explicit.bucket_bytes_cap == explicit.first_bucket_bytes_cap == 25 * MIB
    assert not explicit.small_first_bucket
    for bad in (0, -1, 1025, 1.5, True, "25"):
        with pytest.raises(DdpBucketError):
            CapacityConfig(bad)


def test_limits_follow_compute_bucket_size_limits():
    assert construction_limits(CapacityConfig(None), find_unused_parameters=False) == (
        NO_SIZE_LIMIT,
    )
    assert construction_limits(CapacityConfig(None), find_unused_parameters=True) == (
        MIB,
        25 * MIB,
    )
    assert construction_limits(CapacityConfig(5), find_unused_parameters=True) == (
        5 * MIB,
    )
    assert rebuild_limits(CapacityConfig(5)) == (5 * MIB, 5 * MIB)
    with pytest.raises(DdpBucketError):
        construction_limits(CapacityConfig(5), find_unused_parameters=1)


def test_the_worked_mlp_example_closes_buckets_at_equality():
    specs = parameter_specs("mlp", SMALL_GPT2)
    assert [spec.nbytes for spec in specs] == [
        MIB,
        4096,
        4 * MIB,
        4096,
        MIB,
        1024,
        16384,
        64,
    ]
    rebuilt = {
        None: [[7, 6, 5, 4], [3, 2, 1, 0]],
        1: [[7, 6, 5, 4], [3, 2], [1, 0]],
        5: [[7, 6, 5, 4, 3, 2], [1, 0]],
        25: [[7, 6, 5, 4, 3, 2, 1, 0]],
        100: [[7, 6, 5, 4, 3, 2, 1, 0]],
    }
    for cap, expected in rebuilt.items():
        result = simulate(specs, bucket_cap_mb=cap)
        assert layout(result.construction) == [[0, 1, 2, 3, 4, 5, 6, 7]]
        assert result.construction[0].size_limit == NO_SIZE_LIMIT
        assert layout(result.rebuilt) == expected
        assert result.final == result.rebuilt
    default = simulate(specs, bucket_cap_mb=None).rebuilt
    assert [bucket.size_bytes for bucket in default] == [1066048, 5251072]
    assert [bucket.size_limit for bucket in default] == [MIB, 25 * MIB]
    # With unused-parameter search the 1 MiB first weight alone reaches the
    # 1 MiB limit, and after the reversal its small bucket is the last one.
    searched = simulate(specs, bucket_cap_mb=1, find_unused_parameters=True)
    assert searched.rebuilt is None and searched.ready_order is None
    assert layout(searched.construction) == [[5, 6, 7], [3, 4], [1, 2], [0]]
    assert layout(
        simulate(specs, bucket_cap_mb=None, find_unused_parameters=True).construction
    ) == [[1, 2, 3, 4, 5, 6, 7], [0]]


def test_dtype_keys_keep_their_own_limits_and_open_bucket_order():
    specs = parameter_specs("mixed", SMALL_GPT2)
    assert [spec.dtype for spec in specs] == ["float32"] * 2 + ["float64"] * 2 + [
        "float32"
    ] * 2 + ["float64"] * 2
    default = simulate(specs, bucket_cap_mb=None)
    assert layout(default.construction) == [[2, 3, 6, 7], [0, 1, 4, 5]]
    assert [bucket.dtype for bucket in default.construction] == ["float64", "float32"]
    assert layout(default.rebuilt) == [[7, 6, 3, 2], [5, 4, 1, 0]]
    # Under 5 MiB neither key closes a bucket, so both stay open and follow in
    # the reverse of first appearance: float64 appeared first, so float32 leads.
    assert layout(simulate(specs, bucket_cap_mb=5).rebuilt) == [
        [5, 4, 1, 0],
        [7, 6, 3, 2],
    ]
    assert layout(
        simulate(specs, bucket_cap_mb=None, find_unused_parameters=True).construction
    ) == [[5], [3, 6, 7], [2], [0, 1, 4]]


def test_three_keys_with_two_open_buckets_are_refused_only_in_a_rebuild():
    specs = (
        ParameterSpec("a", 4, "float32"),
        ParameterSpec("b", 4, "float64"),
        ParameterSpec("c", 4, "float16"),
    )
    with pytest.raises(DdpBucketError, match="standard library"):
        simulate(specs, bucket_cap_mb=25)
    construction = simulate(specs, bucket_cap_mb=25, find_unused_parameters=True)
    assert layout(construction.construction) == [[2], [1], [0]]
    closed = assign_by_size(specs, (2, 1, 0), (8, 8), tensor_indices=True)
    assert closed == (((2,), 8), ((1,), 8), ((0,), 8))


def test_the_ready_order_input_changes_only_the_rebuild():
    specs = parameter_specs("gpt2", SMALL_GPT2)
    registration = simulate(specs, bucket_cap_mb=1)
    assert registration.ready_order == reverse_registration(len(specs))
    swapped = list(reverse_registration(len(specs)))
    swapped[0], swapped[1] = swapped[1], swapped[0]
    observed = simulate(specs, bucket_cap_mb=1, ready_order=swapped)
    assert observed.construction == registration.construction
    assert observed.rebuilt[0].parameters[:2] == (len(specs) - 2, len(specs) - 1)
    for bad in ([0] * len(specs), list(range(len(specs) - 1)), [True] * len(specs)):
        with pytest.raises(DdpBucketError):
            simulate(specs, bucket_cap_mb=1, ready_order=bad)


def test_parameter_contracts_are_strict():
    spec = ParameterSpec("h.0.ln_1.weight", 32, "float32")
    assert parameter_from_mapping(spec.to_mapping()) == spec
    for nbytes in (129, 128.0):
        with pytest.raises(DdpBucketError):
            parameter_from_mapping({**spec.to_mapping(), "nbytes": nbytes})
    with pytest.raises(DdpBucketError):
        parameter_from_mapping({**spec.to_mapping(), "extra": 1})
    for bad in (
        dict(name="a b", numel=1, dtype="float32"),
        dict(name="a", numel=0, dtype="float32"),
        dict(name="a", numel=True, dtype="float32"),
        dict(name="a", numel=1, dtype="int64"),
        dict(name="a", numel=1, dtype="float32", device="CPU!"),
    ):
        with pytest.raises(DdpBucketError):
            ParameterSpec(**bad)
    with pytest.raises(DdpBucketError):
        simulate((spec, spec), bucket_cap_mb=1)
    with pytest.raises(DdpBucketError):
        simulate((), bucket_cap_mb=1)


def test_same_json_keeps_the_json_type_of_a_value():
    assert same_json({"a": [1, 2.5, None]}, {"a": [1, 2.5, None]})
    assert same_json((1, "strong"), [1, "strong"])
    for value, other in ((1, 1.0), (1, True), (0, False), ({"a": 0}, {"a": False})):
        assert value == other and not same_json(value, other)


def test_analytic_lists_match_the_parameter_counts():
    gpt2 = parameter_specs("gpt2", SMALL_GPT2)
    assert sum(spec.numel for spec in gpt2) == expected_gpt2_parameter_count(SMALL_GPT2)
    assert len(gpt2) == 2 + 12 * SMALL_GPT2.layer_count + 2
    assert sum(spec.numel for spec in parameter_specs("mlp", SMALL_GPT2)) == sum(
        inputs * outputs + outputs
        for inputs, outputs in zip(MLP_WIDTHS, MLP_WIDTHS[1:])
    )
    with pytest.raises(DdpBucketError):
        parameter_specs("cnn", SMALL_GPT2)


def test_analytic_lists_match_the_torch_models():
    torch = pytest.importorskip("torch")
    for name in MODEL_NAMES:
        model = build_model(name, SMALL_GPT2, seed=84)
        real = [
            (key, value.numel(), str(value.dtype).removeprefix("torch."))
            for key, value in model.named_parameters()
        ]
        assert real == [
            (spec.name, spec.numel, spec.dtype)
            for spec in parameter_specs(name, SMALL_GPT2)
        ]
        assert all(value.device == torch.device("cpu") for value in model.parameters())


def test_capacity_and_limits_match_the_installed_torch():
    pytest.importorskip("torch.distributed")
    import torch.distributed as dist
    from torch.nn.parallel import distributed

    assert dist._DEFAULT_FIRST_BUCKET_BYTES == DEFAULT_FIRST_BUCKET_BYTES
    assert distributed._DEFAULT_BUCKET_CAP_MB == 25
    for cap in (None, 1, 5, 25, 100):
        real = distributed._BucketCapacityConfig.create(
            bucket_cap_mb=cap, bucket_cap_mb_list=None, use_python_reducer=False
        )
        ours = CapacityConfig(cap)
        assert (real.bucket_bytes_cap, real.first_bucket_bytes_cap) == (
            ours.bucket_bytes_cap,
            ours.first_bucket_bytes_cap,
        )
        for search in (False, True):
            limits, rebuilding = real.compute_bucket_size_limits(
                static_graph=False, find_unused_parameters=search
            )
            assert tuple(limits) == construction_limits(
                ours, find_unused_parameters=search
            )
            assert rebuilding == []


def test_assignment_matches_the_cpp_function_on_random_lists():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch.distributed")
    import torch.distributed as dist

    generator = random.Random(84)
    dtypes = sorted(DTYPE_BYTES)
    for case in range(400):
        keys = generator.sample(dtypes, generator.choice((1, 1, 2, 3)))
        count = generator.randint(1, 12)
        specs = tuple(
            ParameterSpec(
                f"p{index}",
                generator.choice((1, 3, 64, 1000, 4096)),
                keys[index % len(keys)],
            )
            for index in range(count)
        )
        limits = [generator.choice((1, 256, 4096, 20000, 10**9)) for _ in range(3)]
        limits = limits[: generator.randint(1, 3)]
        tensors = [
            torch.empty(spec.numel, dtype=getattr(torch, spec.dtype)) for spec in specs
        ]
        real, real_limits = dist._compute_bucket_assignment_by_size(
            tensors, limits, [False] * count
        )
        ours = assign_by_size(specs, range(count), limits, tensor_indices=False)
        assert [list(indices) for indices, _ in ours] == real, case
        assert [limit for _, limit in ours] == real_limits, case
        order = list(range(count))
        generator.shuffle(order)
        try:
            ours = assign_by_size(specs, order, limits, tensor_indices=True)
        except DdpBucketError:
            assert len(keys) >= 3
            continue
        real, real_limits = dist._compute_bucket_assignment_by_size(
            [tensors[index] for index in order], limits, [False] * count, order
        )
        assert [list(indices) for indices, _ in ours] == real, case
        assert [limit for _, limit in ours] == real_limits, case
