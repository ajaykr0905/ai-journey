"""Exact step schedules of an all-reduce among n ranks, and their run on NumPy.

Every rank starts with a buffer of S elements and must end with the sum of all
n buffers. A schedule is a list of steps. Each transfer of a step reads its
source as the source held it when the step began, so the order of the
transfers inside a step cannot change the result. A transfer moves one chunk,
a half-open element range, to another rank. The receiver adds the chunk into
the same range (``reduce``) or writes it over that range (``copy``).

One declared cost model prices a schedule. A rank sends on one path and
receives on a second path at the same time. All messages that a rank sends in
one step share its send path, and all that it receives share its receive
path. Thus a step takes ``alpha + beta x`` the largest byte count that one
rank sends or receives in that step. The sum of those largest counts over the
steps is the critical path bytes of the schedule, the beta coefficient of its
time.

A link is one ordered pair of ranks that a transfer names. The schedule
records the bytes of every link in every step. When S is less than the number
of chunks, some chunks are empty. A transfer of an empty chunk moves 0 bytes,
but it still names its link. Thus the step loads list that link with 0 bytes,
and ``Schedule.counts().links`` counts it.

``run_schedule`` holds int64 values, so every sum is exact in any order. It
also counts, for each rank, source rank and element, how many times the input
of that source entered the result of that rank. A correct all-reduce ends
with every count at 1, so a missing or doubled contribution cannot hide
behind a correct sum.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256

import numpy

from .kernel_metal_reference import MAX_SEED

OPERATIONS = ("reduce", "copy")
MAX_RANKS = 64
MAX_ELEMENTS = 1 << 40
MAX_ELEMENT_BYTES = 16
MAX_CELLS = 1 << 22
INPUT_BOUND = 1 << 20
_SLUG = re.compile(r"[a-z][a-z0-9_]{0,62}")


class CollectiveError(ValueError):
    """Raised when a collective lab input, schedule, model or report breaks its contract."""


def require_int(value: object, name: str, low: int, high: int) -> int:
    """Return ``value`` if it is an int in [low, high]; a bool never passes."""

    if type(value) is not int or not low <= value <= high:
        raise CollectiveError(f"{name} must be an integer in [{low}, {high}]")
    return value


def require_shape(ranks: object, elements: object, element_bytes: object) -> None:
    """Refuse a rank count, a buffer length or an element width out of range."""

    require_int(ranks, "ranks", 2, MAX_RANKS)
    require_int(elements, "elements", 1, MAX_ELEMENTS)
    require_int(element_bytes, "element_bytes", 1, MAX_ELEMENT_BYTES)


@dataclass(frozen=True)
class Chunk:
    """One half-open element range [start, stop) of the buffer."""

    index: int
    start: int
    stop: int

    def __post_init__(self) -> None:
        require_int(self.index, "chunk index", 0, MAX_ELEMENTS)
        require_int(self.start, "chunk start", 0, MAX_ELEMENTS)
        require_int(self.stop, "chunk stop", self.start, MAX_ELEMENTS)

    @property
    def size(self) -> int:
        return self.stop - self.start

    def to_mapping(self) -> dict[str, int]:
        return {"index": self.index, "start": self.start, "stop": self.stop}


def partition(elements: int, parts: int) -> tuple[Chunk, ...]:
    """Split [0, elements) into ``parts`` chunks whose sizes differ by at most one.

    The first ``elements % parts`` chunks hold one element more, as
    ``numpy.array_split`` does, so a ragged buffer still covers each element
    exactly once. A chunk is empty when ``elements < parts``.
    """

    require_int(elements, "elements", 1, MAX_ELEMENTS)
    require_int(parts, "parts", 1, MAX_RANKS)
    base, extra = divmod(elements, parts)
    chunks, start = [], 0
    for index in range(parts):
        stop = start + base + (1 if index < extra else 0)
        chunks.append(Chunk(index, start, stop))
        start = stop
    return tuple(chunks)


@dataclass(frozen=True)
class Transfer:
    """One chunk that one rank sends to another rank in one step."""

    source: int
    destination: int
    chunk: int
    start: int
    stop: int
    operation: str

    def __post_init__(self) -> None:
        require_int(self.source, "source", 0, MAX_RANKS - 1)
        require_int(self.destination, "destination", 0, MAX_RANKS - 1)
        if self.source == self.destination:
            raise CollectiveError("a transfer must go to another rank")
        require_int(self.chunk, "chunk", 0, MAX_ELEMENTS)
        require_int(self.start, "start", 0, MAX_ELEMENTS)
        require_int(self.stop, "stop", self.start, MAX_ELEMENTS)
        if self.operation not in OPERATIONS:
            raise CollectiveError(f"operation must be one of {OPERATIONS}")

    @property
    def elements(self) -> int:
        return self.stop - self.start

    def to_mapping(self, element_bytes: int) -> dict[str, object]:
        return {
            "source": self.source,
            "destination": self.destination,
            "chunk": self.chunk,
            "start": self.start,
            "stop": self.stop,
            "bytes": self.elements * element_bytes,
            "operation": self.operation,
        }


@dataclass(frozen=True)
class Step:
    """The transfers that start together, under one phase name."""

    phase: str
    transfers: tuple[Transfer, ...]

    def __post_init__(self) -> None:
        if type(self.phase) is not str or _SLUG.fullmatch(self.phase) is None:
            raise CollectiveError("a phase must be a lowercase identifier")
        if type(self.transfers) is not tuple or not self.transfers:
            raise CollectiveError("a step must hold at least one transfer")
        for transfer in self.transfers:
            if type(transfer) is not Transfer:
                raise TypeError("each transfer must be Transfer")


@dataclass(frozen=True)
class StepLoad:
    """Bytes that each rank sends and receives in one step, and each link's bytes."""

    sent: tuple[int, ...]
    received: tuple[int, ...]
    links: tuple[tuple[int, int, int], ...]

    @property
    def critical(self) -> int:
        """The largest byte count on one send or receive path: the step's beta term."""

        return max(max(self.sent), max(self.received))

    def to_mapping(self) -> dict[str, object]:
        return {
            "sent_bytes": list(self.sent),
            "received_bytes": list(self.received),
            "critical_bytes": self.critical,
            "links": [
                {"source": source, "destination": destination, "bytes": size}
                for source, destination, size in self.links
            ],
        }


@dataclass(frozen=True)
class ScheduleCounts:
    """The step and byte counts that the alpha-beta model and the metrics read.

    ``links`` counts each link that a transfer names, also a link that moves
    only empty chunks and thus 0 bytes.
    """

    steps: int
    critical_bytes: int
    total_bytes: int
    max_rank_sent_bytes: int
    max_rank_received_bytes: int
    max_link_bytes: int
    links: int

    def to_mapping(self) -> dict[str, int]:
        return {
            "steps": self.steps,
            "critical_bytes": self.critical_bytes,
            "total_bytes": self.total_bytes,
            "max_rank_sent_bytes": self.max_rank_sent_bytes,
            "max_rank_received_bytes": self.max_rank_received_bytes,
            "max_link_bytes": self.max_link_bytes,
            "links": self.links,
        }


def _overlap(first: Transfer, second: Transfer) -> bool:
    return max(first.start, second.start) < min(first.stop, second.stop)


def _check_writes(step: Step) -> None:
    """Refuse a step whose writes into one rank could depend on transfer order.

    Two reductions may add into the same range of a rank in one step, as the
    two children of a tree node do. A copy must not touch a range that any
    other transfer of the step writes into the same rank.
    """

    for index, first in enumerate(step.transfers):
        for second in step.transfers[index + 1 :]:
            if (
                first.destination == second.destination
                and "copy" in (first.operation, second.operation)
                and _overlap(first, second)
            ):
                raise CollectiveError(
                    f"rank {first.destination} receives a copy that overlaps "
                    "another write of the same step"
                )


@dataclass(frozen=True)
class Schedule:
    """Every step of one all-reduce algorithm for one rank count and buffer."""

    algorithm: str
    ranks: int
    elements: int
    element_bytes: int
    chunks: tuple[Chunk, ...]
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        if type(self.algorithm) is not str or _SLUG.fullmatch(self.algorithm) is None:
            raise CollectiveError("algorithm must be a lowercase identifier")
        require_shape(self.ranks, self.elements, self.element_bytes)
        if type(self.chunks) is not tuple or not self.chunks:
            raise CollectiveError("a schedule must name its chunks")
        start = 0
        for index, chunk in enumerate(self.chunks):
            if type(chunk) is not Chunk or chunk.index != index:
                raise CollectiveError("chunks must be Chunk values in index order")
            if chunk.start != start:
                raise CollectiveError("chunks must cover the buffer in order")
            start = chunk.stop
        if start != self.elements:
            raise CollectiveError("chunks must cover every element exactly once")
        if type(self.steps) is not tuple or not self.steps:
            raise CollectiveError("a schedule must hold at least one step")
        for step in self.steps:
            if type(step) is not Step:
                raise TypeError("each step must be Step")
            for transfer in step.transfers:
                if max(transfer.source, transfer.destination) >= self.ranks:
                    raise CollectiveError("a transfer names a rank out of range")
                if transfer.chunk >= len(self.chunks):
                    raise CollectiveError("a transfer names an unknown chunk")
                chunk = self.chunks[transfer.chunk]
                if (transfer.start, transfer.stop) != (chunk.start, chunk.stop):
                    raise CollectiveError("a transfer must move its whole chunk")
            _check_writes(step)

    @property
    def message_bytes(self) -> int:
        """The buffer size S in bytes, the size that nccl-tests reports."""

        return self.elements * self.element_bytes

    def step_loads(self) -> tuple[StepLoad, ...]:
        """Return the per-rank and per-link bytes of each step."""

        loads = []
        for step in self.steps:
            sent = [0] * self.ranks
            received = [0] * self.ranks
            links: dict[tuple[int, int], int] = {}
            for transfer in step.transfers:
                size = transfer.elements * self.element_bytes
                sent[transfer.source] += size
                received[transfer.destination] += size
                key = (transfer.source, transfer.destination)
                links[key] = links.get(key, 0) + size
            loads.append(
                StepLoad(
                    sent=tuple(sent),
                    received=tuple(received),
                    links=tuple(
                        (source, destination, size)
                        for (source, destination), size in sorted(links.items())
                    ),
                )
            )
        return tuple(loads)

    def counts(self) -> ScheduleCounts:
        """Count steps, critical path bytes, rank totals and link totals."""

        loads = self.step_loads()
        sent = [0] * self.ranks
        received = [0] * self.ranks
        links: dict[tuple[int, int], int] = {}
        for load in loads:
            for rank in range(self.ranks):
                sent[rank] += load.sent[rank]
                received[rank] += load.received[rank]
            for source, destination, size in load.links:
                links[(source, destination)] = (
                    links.get((source, destination), 0) + size
                )
        return ScheduleCounts(
            steps=len(self.steps),
            critical_bytes=sum(load.critical for load in loads),
            total_bytes=sum(sent),
            max_rank_sent_bytes=max(sent),
            max_rank_received_bytes=max(received),
            max_link_bytes=max(links.values()),
            links=len(links),
        )

    def steps_mapping(self) -> list[dict[str, object]]:
        """Return each step: its phase, its transfers and its loads."""

        return [
            {
                "step": index,
                "phase": step.phase,
                "transfers": [
                    transfer.to_mapping(self.element_bytes)
                    for transfer in step.transfers
                ],
                **load.to_mapping(),
            }
            for index, (step, load) in enumerate(
                zip(self.steps, self.step_loads()), start=1
            )
        ]


def require_runnable(ranks: int, elements: int) -> None:
    """Refuse a run whose contribution counts would pass ``MAX_CELLS``.

    The check runs before any buffer exists, so a large S fails at once
    instead of allocating gigabytes of inputs first.
    """

    if ranks * ranks * elements > MAX_CELLS:
        raise CollectiveError(
            f"a run tracks ranks * ranks * elements counts, at most {MAX_CELLS}"
        )


def run_schedule(
    schedule: Schedule, inputs: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Run every step on int64 buffers; return the values and the contribution counts.

    ``counts[r, o, i]`` is how many times the input of rank ``o`` entered
    element ``i`` on rank ``r``.
    """

    if type(schedule) is not Schedule:
        raise TypeError("schedule must be Schedule")
    ranks, elements = schedule.ranks, schedule.elements
    require_runnable(ranks, elements)
    if (
        not isinstance(inputs, numpy.ndarray)
        or inputs.dtype != numpy.int64
        or inputs.shape != (ranks, elements)
    ):
        raise CollectiveError(
            f"inputs must be an int64 array of shape {ranks, elements}"
        )
    values = inputs.copy()
    counts = numpy.zeros((ranks, ranks, elements), dtype=numpy.int64)
    for rank in range(ranks):
        counts[rank, rank, :] = 1
    for step in schedule.steps:
        held_values = values.copy()
        held_counts = counts.copy()
        for transfer in step.transfers:
            part = slice(transfer.start, transfer.stop)
            source, destination = transfer.source, transfer.destination
            if transfer.operation == "reduce":
                values[destination, part] += held_values[source, part]
                counts[destination, :, part] += held_counts[source, :, part]
            else:
                values[destination, part] = held_values[source, part]
                counts[destination, :, part] = held_counts[source, :, part]
    return values, counts


def seeded_inputs(seed: int, ranks: int, elements: int) -> numpy.ndarray:
    """Return int64 inputs in [-2**20, 2**20) from one seeded NumPy stream."""

    require_int(seed, "seed", 0, MAX_SEED)
    require_int(ranks, "ranks", 2, MAX_RANKS)
    require_int(elements, "elements", 1, MAX_ELEMENTS)
    require_runnable(ranks, elements)
    generator = numpy.random.default_rng([seed, ranks, elements])
    return generator.integers(
        -INPUT_BOUND, INPUT_BOUND, size=(ranks, elements), dtype=numpy.int64
    )


def int64_sha256(values: numpy.ndarray) -> str:
    """Return the SHA-256 of little-endian int64 bytes, in C order."""

    return sha256(numpy.ascontiguousarray(values, dtype="<i8").tobytes()).hexdigest()


@dataclass(frozen=True)
class AllReduceCheck:
    """The result of one schedule run against ``numpy.sum`` on every rank."""

    algorithm: str
    ranks: int
    elements: int
    seed: int
    input_sha256: str
    sum_sha256: str
    ranks_matching_sum: int
    contributions_exact: bool

    @property
    def passed(self) -> bool:
        return self.ranks_matching_sum == self.ranks and self.contributions_exact

    def to_mapping(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "ranks": self.ranks,
            "elements": self.elements,
            "seed": self.seed,
            "input_sha256": self.input_sha256,
            "sum_sha256": self.sum_sha256,
            "ranks_matching_sum": self.ranks_matching_sum,
            "contributions_exact": self.contributions_exact,
        }


def check_allreduce(schedule: Schedule, seed: int) -> AllReduceCheck:
    """Run a schedule on seeded inputs and compare every rank with ``numpy.sum``."""

    if type(schedule) is not Schedule:
        raise TypeError("schedule must be Schedule")
    require_runnable(schedule.ranks, schedule.elements)
    inputs = seeded_inputs(seed, schedule.ranks, schedule.elements)
    values, counts = run_schedule(schedule, inputs)
    expected = numpy.sum(inputs, axis=0, dtype=numpy.int64)
    return AllReduceCheck(
        algorithm=schedule.algorithm,
        ranks=schedule.ranks,
        elements=schedule.elements,
        seed=seed,
        input_sha256=int64_sha256(inputs),
        sum_sha256=int64_sha256(expected),
        ranks_matching_sum=sum(
            bool(numpy.array_equal(values[rank], expected))
            for rank in range(schedule.ranks)
        ),
        contributions_exact=bool((counts == 1).all()),
    )
