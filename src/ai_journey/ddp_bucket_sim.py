"""Exact simulator of how DistributedDataParallel puts gradients into buckets.

It restates the bucket rules of torch 2.15.0 in plain Python, so a report
can be checked on any host without torch. The rules come from these files of
the installed torch (paths are relative to the ``torch`` package):

- ``nn/parallel/distributed.py``: ``_BucketCapacityConfig.create`` sets the
  cap (25 MiB when ``bucket_cap_mb`` is None) and the first-bucket cap, which
  is ``dist._DEFAULT_FIRST_BUCKET_BYTES`` (1 MiB) only when ``bucket_cap_mb``
  is None and equals the cap otherwise.
  ``_BucketCapacityConfig.compute_bucket_size_limits`` gives one unlimited
  bucket at construction unless ``find_unused_parameters`` is true.
  ``DistributedDataParallel._build_params_for_reducer`` keeps parameters in
  registration order, drops shared ones, and ``_ddp_init_helper`` reverses
  the bucket list. ``_pre_forward`` rebuilds the buckets once, in the second
  forward pass.
- ``include/torch/csrc/distributed/c10d/reducer.hpp``: ``rebuild_buckets``
  uses the order in which gradients became ready in the first backward pass,
  ``should_rebuild_buckets`` skips the rebuild when ``find_unused_parameters``
  is true, ``kDefaultFirstBucketBytes`` is 1 MiB, and
  ``compute_bucket_assignment_by_size`` fills one bucket for each dtype and
  device key.

The C++ body of ``compute_bucket_assignment_by_size`` is not in the wheel.
Its behavior here is the one that ``dist._compute_bucket_assignment_by_size``
shows, and the tests compare the two. A bucket closes when its size reaches
the current limit (``>=``). Each key has its own limit sequence. Without
tensor indices (construction) the buckets are sorted by their smallest
index. With tensor indices (rebuild) the closed buckets keep their closing
order and the open buckets follow in the iteration order of a C++
``std::unordered_map``. On this host (libc++) two keys come out in the
reverse of first appearance. The libstdc++ insertion rule gives the same
order for two keys, and the property test checks it wherever it runs. For
three or more keys the two libraries can differ, so the simulator refuses a
rebuild that leaves two or more of them open.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .memory_access_plan import canonical_json_bytes

MODELED_TORCH = "2.15.0"
MIB = 1024 * 1024
DEFAULT_BUCKET_CAP_MB = 25
DEFAULT_FIRST_BUCKET_BYTES = MIB
NO_SIZE_LIMIT = 2**63 - 1
DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
READY_ORDER_REVERSE = "reverse_registration"
READY_ORDER_OBSERVED = "observed"
SOURCES = (
    "torch/nn/parallel/distributed.py: _BucketCapacityConfig.create",
    "torch/nn/parallel/distributed.py: "
    "_BucketCapacityConfig.compute_bucket_size_limits",
    "torch/nn/parallel/distributed.py: "
    "DistributedDataParallel._build_params_for_reducer",
    "torch/nn/parallel/distributed.py: DistributedDataParallel._ddp_init_helper",
    "torch/nn/parallel/distributed.py: DistributedDataParallel._pre_forward",
    "torch/include/torch/csrc/distributed/c10d/reducer.hpp: Reducer::rebuild_buckets",
    "torch/include/torch/csrc/distributed/c10d/reducer.hpp: "
    "Reducer::should_rebuild_buckets",
    "torch/include/torch/csrc/distributed/c10d/reducer.hpp: "
    "compute_bucket_assignment_by_size",
    "torch/include/torch/csrc/distributed/c10d/reducer.hpp: kDefaultFirstBucketBytes",
)
UNMODELED = (
    "static_graph=True",
    "bucket_cap_mb_list",
    "sparse gradients",
    "DDP_SET_LAST_BUCKET_CAP=1",
    "three or more dtype or device keys with two or more open buckets at the end "
    "of a rebuild",
)
_NAME = re.compile(r"[A-Za-z0-9_.]{1,128}")
_DEVICE = re.compile(r"[a-z]{2,8}(:[0-9]{1,2})?")


class DdpBucketError(ValueError):
    """A bucket input, rule or report of the Day 84 lab is invalid."""


def _count(value: object, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise DdpBucketError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def same_json(value: object, expected: object) -> bool:
    """True only when both values encode to the same canonical JSON bytes.

    Python's ``==`` makes ``1``, ``1.0`` and ``True`` equal, so a resealed
    report could change the JSON type of a field and still compare equal.
    The lab compares recorded fields with rebuilt or planned ones this way.
    """

    return canonical_json_bytes(value) == canonical_json_bytes(expected)


@dataclass(frozen=True)
class ParameterSpec:
    """One gradient tensor as the reducer sees it: name, size, dtype, device."""

    name: str
    numel: int
    dtype: str
    device: str = "cpu"

    def __post_init__(self) -> None:
        if type(self.name) is not str or _NAME.fullmatch(self.name) is None:
            raise DdpBucketError("parameter name must be a short dotted token")
        _count(self.numel, "numel", 1, 2**40)
        if type(self.dtype) is not str or self.dtype not in DTYPE_BYTES:
            raise DdpBucketError(f"dtype must be one of {sorted(DTYPE_BYTES)}")
        if type(self.device) is not str or _DEVICE.fullmatch(self.device) is None:
            raise DdpBucketError("device must be a short device token")

    @property
    def nbytes(self) -> int:
        """Bytes of the gradient, the unit of every bucket limit."""

        return self.numel * DTYPE_BYTES[self.dtype]

    def to_mapping(self) -> dict[str, object]:
        return {
            "name": self.name,
            "numel": self.numel,
            "dtype": self.dtype,
            "device": self.device,
            "nbytes": self.nbytes,
        }


def parameter_from_mapping(payload: object) -> ParameterSpec:
    """Read one recorded parameter; the byte count must agree with its dtype."""

    if type(payload) is not dict or set(payload) != {
        "name",
        "numel",
        "dtype",
        "device",
        "nbytes",
    }:
        raise DdpBucketError("parameter fields do not match")
    spec = ParameterSpec(
        payload["name"], payload["numel"], payload["dtype"], payload["device"]
    )
    if not same_json(payload["nbytes"], spec.nbytes):
        raise DdpBucketError("parameter nbytes does not match numel and dtype")
    return spec


def _caps(bucket_cap_mb: object) -> tuple[int, int]:
    if bucket_cap_mb is None:
        return DEFAULT_BUCKET_CAP_MB * MIB, DEFAULT_FIRST_BUCKET_BYTES
    cap = _count(bucket_cap_mb, "bucket_cap_mb", 1, 1024) * MIB
    return cap, cap


@dataclass(frozen=True)
class CapacityConfig:
    """The two byte caps that torch derives from bucket_cap_mb.

    Mirrors _BucketCapacityConfig.create for one integer cap or None. The
    first bucket is small only when the caller keeps the default, so a run
    that passes bucket_cap_mb=25 has no 1 MiB first bucket.
    """

    bucket_cap_mb: int | None

    def __post_init__(self) -> None:
        _caps(self.bucket_cap_mb)

    @property
    def bucket_bytes_cap(self) -> int:
        return _caps(self.bucket_cap_mb)[0]

    @property
    def first_bucket_bytes_cap(self) -> int:
        return _caps(self.bucket_cap_mb)[1]

    @property
    def small_first_bucket(self) -> bool:
        """True only for the default cap: an explicit cap has no small bucket."""

        return self.first_bucket_bytes_cap < self.bucket_bytes_cap

    def to_mapping(self) -> dict[str, object]:
        return {
            "bucket_cap_mb": self.bucket_cap_mb,
            "bucket_bytes_cap": self.bucket_bytes_cap,
            "first_bucket_bytes_cap": self.first_bucket_bytes_cap,
            "small_first_bucket": self.small_first_bucket,
        }


def construction_limits(
    capacity: CapacityConfig, *, find_unused_parameters: bool
) -> tuple[int, ...]:
    """Mirror ``compute_bucket_size_limits`` for ``static_graph=False``.

    Without unused-parameter search the order of registration is not trusted,
    so torch builds one unlimited bucket for each key until the rebuild.
    """

    if type(find_unused_parameters) is not bool:
        raise DdpBucketError("find_unused_parameters must be a boolean")
    if not find_unused_parameters:
        return (NO_SIZE_LIMIT,)
    if capacity.small_first_bucket:
        return (capacity.first_bucket_bytes_cap, capacity.bucket_bytes_cap)
    return (capacity.bucket_bytes_cap,)


def rebuild_limits(capacity: CapacityConfig) -> tuple[int, int]:
    """The two limits that ``Reducer::rebuild_buckets`` always passes."""

    return (capacity.first_bucket_bytes_cap, capacity.bucket_bytes_cap)


@dataclass(frozen=True)
class Bucket:
    """One reducer bucket: registration indices in bucket order and its bytes."""

    index: int
    parameters: tuple[int, ...]
    size_bytes: int
    size_limit: int
    dtype: str
    device: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "index": self.index,
            "parameters": list(self.parameters),
            "size_bytes": self.size_bytes,
            "size_limit": self.size_limit,
            "dtype": self.dtype,
            "device": self.device,
        }


def _check_order(order: Sequence[int], count: int) -> tuple[int, ...]:
    order = tuple(order)
    if any(type(item) is not int for item in order) or sorted(order) != list(
        range(count)
    ):
        raise DdpBucketError("an order must hold every parameter index once")
    return order


def assign_by_size(
    parameters: Sequence[ParameterSpec],
    order: Sequence[int],
    limits: Sequence[int],
    *,
    tensor_indices: bool,
) -> tuple[tuple[tuple[int, ...], int], ...]:
    """Mirror ``compute_bucket_assignment_by_size`` on parameters in ``order``.

    ``tensor_indices`` false is the construction call: buckets are sorted by
    their smallest index. True is the rebuild call: no sort, and the open
    buckets follow in the unordered-map order described in the module text.
    Returns (indices, size limit) pairs.
    """

    specs = tuple(parameters)
    if not specs or any(type(spec) is not ParameterSpec for spec in specs):
        raise DdpBucketError("parameters must be a nonempty ParameterSpec sequence")
    order = _check_order(order, len(specs))
    limits = tuple(limits)
    if not limits or any(
        type(limit) is not int or not 1 <= limit <= NO_SIZE_LIMIT for limit in limits
    ):
        raise DdpBucketError("limits must be positive integers")
    if type(tensor_indices) is not bool:
        raise DdpBucketError("tensor_indices must be a boolean")
    result: list[tuple[tuple[int, ...], int]] = []
    # Per key: [indices, bytes, current limit]. Dict order is the order in
    # which each key first appeared, as std::unordered_map::operator[] inserts.
    accumulators: dict[tuple[str, str], list] = {}
    positions: dict[tuple[str, str], int] = {}
    for index in order:
        spec = specs[index]
        key = (spec.dtype, spec.device)
        indices, size, _ = accumulators.setdefault(key, [[], 0, 0])
        indices.append(index)
        limit = limits[positions.setdefault(key, 0)]
        accumulators[key] = [indices, size + spec.nbytes, limit]
        if size + spec.nbytes >= limit:
            result.append((tuple(indices), limit))
            accumulators[key] = [[], 0, 0]
            positions[key] = min(positions[key] + 1, len(limits) - 1)
    remaining = [entry for entry in accumulators.values() if entry[0]]
    if tensor_indices and len(accumulators) >= 3 and len(remaining) >= 2:
        raise DdpBucketError(
            "the order of open buckets for three or more keys depends on the C++ "
            "standard library"
        )
    if tensor_indices:
        remaining.reverse()
    result.extend((tuple(indices), limit) for indices, _, limit in remaining)
    if not tensor_indices:
        result.sort(key=lambda item: min(item[0]))
    return tuple(result)


def _buckets(
    specs: tuple[ParameterSpec, ...],
    pairs: Sequence[tuple[tuple[int, ...], int]],
) -> tuple[Bucket, ...]:
    return tuple(
        Bucket(
            position,
            indices,
            sum(specs[index].nbytes for index in indices),
            limit,
            specs[indices[0]].dtype,
            specs[indices[0]].device,
        )
        for position, (indices, limit) in enumerate(pairs)
    )


@dataclass(frozen=True)
class BucketLayout:
    """The construction buckets and, without unused-parameter search, the rebuild.

    ``final`` is the layout that every step after the rebuild uses.
    """

    capacity: CapacityConfig
    find_unused_parameters: bool
    ready_order: tuple[int, ...] | None
    construction: tuple[Bucket, ...]
    rebuilt: tuple[Bucket, ...] | None

    @property
    def final(self) -> tuple[Bucket, ...]:
        return self.construction if self.rebuilt is None else self.rebuilt

    def to_mapping(self) -> dict[str, object]:
        return {
            "capacity": self.capacity.to_mapping(),
            "find_unused_parameters": self.find_unused_parameters,
            "ready_order": None if self.ready_order is None else list(self.ready_order),
            "construction": [bucket.to_mapping() for bucket in self.construction],
            "rebuilt": None
            if self.rebuilt is None
            else [bucket.to_mapping() for bucket in self.rebuilt],
        }


def reverse_registration(count: int) -> tuple[int, ...]:
    """The textbook gradient order: last registered parameter first."""

    _count(count, "parameter count", 1, 1_000_000)
    return tuple(range(count - 1, -1, -1))


def simulate(
    parameters: Sequence[ParameterSpec],
    *,
    bucket_cap_mb: int | None,
    find_unused_parameters: bool = False,
    ready_order: Sequence[int] | None = None,
) -> BucketLayout:
    """Predict both bucket layouts of one DDP wrapper.

    ``parameters`` is the deduplicated registration order. ``ready_order`` is
    the order in which the first backward pass made gradients ready; None
    takes the reverse registration order. Torch uses the real order, so an
    exact prediction needs it whenever autograd does not follow the reverse.
    """

    specs = tuple(parameters)
    if not specs or any(type(spec) is not ParameterSpec for spec in specs):
        raise DdpBucketError("parameters must be a nonempty ParameterSpec sequence")
    if len({spec.name for spec in specs}) != len(specs):
        raise DdpBucketError("parameter names must be unique")
    capacity = CapacityConfig(bucket_cap_mb)
    limits = construction_limits(
        capacity, find_unused_parameters=find_unused_parameters
    )
    pairs = assign_by_size(specs, range(len(specs)), limits, tensor_indices=False)
    construction = _buckets(specs, tuple(reversed(pairs)))
    if find_unused_parameters:
        return BucketLayout(capacity, True, None, construction, None)
    order = (
        reverse_registration(len(specs))
        if ready_order is None
        else _check_order(ready_order, len(specs))
    )
    rebuilt = _buckets(
        specs,
        assign_by_size(specs, order, rebuild_limits(capacity), tensor_indices=True),
    )
    return BucketLayout(capacity, False, order, construction, rebuilt)
