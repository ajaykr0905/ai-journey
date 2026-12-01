"""First-come-first-serve decode steps that preempt the latest group when blocks run out.

Section 4.5 of the paper serves requests in arrival order, preempts the
latest arrivals first, and preempts all blocks of a sequence group or none.
This module drives the block manager with that policy, one step at a time:

1. Decode. Each running group, earliest first, appends the next output
   token of every live sequence. It first needs ``append_need`` free blocks.
   While the free list holds fewer, the latest running group is preempted.
   That can be the group itself, which then waits.
2. Swap in. If no group was preempted in this step, swapped groups come
   back earliest first while they fit.
3. Admit. If no group was preempted in this step and no group is swapped
   out, arrived groups enter earliest first while they fit: a new request
   stores its prompt and a recomputed one stores all its kept tokens. The
   first group that does not fit stops the admission, so no group jumps the
   queue.
4. Finish. A sequence that has stored all its output tokens is read back
   through its table, compared with its prompt and outputs, and freed.

A group fits when the free list holds its blocks plus one block for each of
its sequences. That reserve is only a test when a group enters or returns,
not a block held for the group: in the next step earlier groups decode
first and can take it, so a group can still be preempted at its first
decode step. Mode ``swap`` swaps every preempted group out to the CPU. Mode
``recompute`` evicts a group of one sequence and swaps a group of several. A
request must fit alone: its unshared blocks at the end plus one block for
each sequence must not exceed the GPU pool, so the earliest group always
makes progress.

Section 4.5 of the paper bounds the blocks swapped to the CPU by the GPU
pool. These rules do not keep that bound: running groups grow while swapped
groups wait, so the swapped blocks can need more than a CPU pool as large as
the GPU pool. ``swap_out`` then raises ``SwapSpaceError`` and the run stops.
"""

from __future__ import annotations

from bisect import insort
from dataclasses import dataclass

from .paged_kv_blocks import (
    CPU,
    GPU,
    MAX_GROUP_SEQUENCES,
    WAITING,
    BlockManager,
    PagedKVError,
    PoolConfig,
    blocks_for,
    require_int,
    require_name,
)

SWAP = "swap"
RECOMPUTE = "recompute"
MODES = (SWAP, RECOMPUTE)
MAX_REQUESTS = 4096
MAX_ARRIVAL = 1 << 20
MAX_STEPS = 1 << 20


class SchedulerError(PagedKVError):
    """Raised when a run cannot proceed or a finished sequence reads back wrong."""


def _token_tuple(values: object, label: str) -> tuple[int, ...]:
    if type(values) is not tuple or not values:
        raise PagedKVError(f"{label} must be a nonempty tuple of token ids")
    for value in values:
        require_int(value, f"a {label} token id", 0, (1 << 31) - 1)
    return values


@dataclass(frozen=True)
class Request:
    """A group: one prompt, the output tokens of each sample, and its arrival step.

    Sample i is the sequence ``<name>.<i>``. A sequence name has the same
    limit of 32 characters as a request name. So a request name must leave
    space for the index of its last sample.
    """

    name: str
    prompt: tuple[int, ...]
    outputs: tuple[tuple[int, ...], ...]
    arrival: int = 0

    def __post_init__(self) -> None:
        require_name(self.name, "request name")
        _token_tuple(self.prompt, "prompt")
        if (
            type(self.outputs) is not tuple
            or not 1 <= len(self.outputs) <= MAX_GROUP_SEQUENCES
        ):
            raise PagedKVError(
                f"outputs must hold 1 to {MAX_GROUP_SEQUENCES} token tuples"
            )
        for output in self.outputs:
            _token_tuple(output, "output")
        require_int(self.arrival, "arrival", 0, MAX_ARRIVAL)
        # Refuse a bad sequence name here. At admission, the scheduler has
        # already removed the request from the waiting queue.
        for sequence in self.sequences:
            require_name(sequence, f"sequence name {sequence}")

    @property
    def sequences(self) -> tuple[str, ...]:
        return tuple(f"{self.name}.{index}" for index in range(len(self.outputs)))

    def worst_blocks(self, block_size: int) -> int:
        """Return the blocks of all samples at their end, as if nothing were shared."""

        return sum(
            blocks_for(len(self.prompt) + len(output), block_size)
            for output in self.outputs
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "name": self.name,
            "prompt_tokens": len(self.prompt),
            "output_tokens": [len(output) for output in self.outputs],
            "arrival": self.arrival,
        }


@dataclass(frozen=True)
class RunSummary:
    """Totals of one run.

    The peaks read the pools after every operation. Each slot-step count
    adds the filled or allocated GPU slots at the end of every step, so their
    ratio is the share of allocated slots that held a token, over the run.
    """

    mode: str
    steps: int
    requests: int
    sequences: int
    verified_sequences: int
    admissions: int
    swap_outs: int
    swap_ins: int
    recomputes: int
    swapped_out_blocks: int
    swapped_in_blocks: int
    recomputed_tokens: int
    appended_tokens: int
    allocations: int
    copies: int
    peak_gpu_blocks: int
    peak_cpu_blocks: int
    filled_slot_steps: int
    allocated_slot_steps: int

    def to_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class FcfsScheduler:
    """Run requests on one block manager with the rules of the module docstring."""

    def __init__(
        self, pool: PoolConfig, requests: tuple[Request, ...], mode: str
    ) -> None:
        if type(pool) is not PoolConfig:
            raise TypeError("pool must be PoolConfig")
        if mode not in MODES:
            raise PagedKVError(f"mode must be one of {MODES}")
        if (
            type(requests) is not tuple
            or not 1 <= len(requests) <= MAX_REQUESTS
            or any(type(request) is not Request for request in requests)
        ):
            raise PagedKVError(f"requests must be a tuple of 1 to {MAX_REQUESTS}")
        names = [request.name for request in requests]
        if len(set(names)) != len(names):
            raise PagedKVError("request names must not repeat")
        arrivals = [request.arrival for request in requests]
        if arrivals != sorted(arrivals):
            raise PagedKVError("requests must be listed in arrival order")
        for request in requests:
            if request.worst_blocks(pool.block_size) + len(request.outputs) > (
                pool.gpu_blocks
            ):
                raise PagedKVError(
                    f"request {request.name} cannot fit alone in {pool.gpu_blocks} "
                    "GPU blocks"
                )
        self.mode = mode
        self.manager = BlockManager(pool)
        self._requests = {request.name: request for request in requests}
        self._rank = {name: index for index, name in enumerate(names)}
        self._outputs = {
            sequence: output
            for request in requests
            for sequence, output in zip(request.sequences, request.outputs)
        }
        self._next = dict.fromkeys(self._outputs, 0)
        self._waiting = list(names)
        self._running: list[str] = []
        self._swapped: list[str] = []
        self.step_count = 0
        self._totals = dict.fromkeys(
            (
                "verified_sequences",
                "admissions",
                "swap_outs",
                "swap_ins",
                "recomputes",
                "swapped_out_blocks",
                "swapped_in_blocks",
                "recomputed_tokens",
                "appended_tokens",
                "allocations",
                "copies",
                "peak_gpu_blocks",
                "peak_cpu_blocks",
                "filled_slot_steps",
                "allocated_slot_steps",
            ),
            0,
        )

    @property
    def done(self) -> bool:
        return not (self._waiting or self._running or self._swapped)

    def queues(self) -> dict[str, list[str]]:
        return {
            "running": list(self._running),
            "swapped": list(self._swapped),
            "waiting": list(self._waiting),
        }

    def step(self) -> list[dict[str, object]]:
        """Run one step and return its events in the order they happened."""

        if self.done:
            raise SchedulerError("every request has finished")
        events: list[dict[str, object]] = []
        preempted = self._decode(events)
        if not preempted:
            self._swap_in(events)
            if not self._swapped:
                self._admit(events)
        # A step may be idle only while the next request has not arrived.
        idle = (
            bool(self._waiting)
            and not (self._running or self._swapped)
            and self._requests[self._waiting[0]].arrival > self.step_count
        )
        if not events and not idle:
            raise SchedulerError(f"step {self.step_count} made no progress")
        manager = self.manager
        self._totals["filled_slot_steps"] += manager.filled_slots(GPU)
        self._totals["allocated_slot_steps"] += (
            manager.used_gpu_blocks * manager.block_size
        )
        self.step_count += 1
        return events

    def run(self, max_steps: int = MAX_STEPS) -> RunSummary:
        """Step until every request finishes; refuse a run longer than max_steps."""

        require_int(max_steps, "max_steps", 1, MAX_STEPS)
        while not self.done:
            if self.step_count >= max_steps:
                raise SchedulerError(f"the run did not finish in {max_steps} steps")
            self.step()
            self.manager.check()
        return self.summary()

    def summary(self) -> RunSummary:
        return RunSummary(
            mode=self.mode,
            steps=self.step_count,
            requests=len(self._requests),
            sequences=len(self._outputs),
            **self._totals,
        )

    # Phases.

    def _decode(self, events: list[dict[str, object]]) -> bool:
        preempted = False
        manager = self.manager
        for group in list(self._running):
            if group not in self._running:
                continue
            need = manager.append_need(group)
            while need > manager.free_gpu_blocks:
                self._preempt(self._running[-1], events)
                preempted = True
                if group not in self._running:
                    break
            if group not in self._running:
                continue
            taken = copied = 0
            for name in manager.sequences(group):
                result = manager.append(name, self._outputs[name][self._next[name]])
                self._next[name] += 1
                taken += result.allocated is not None
                copied += result.copied_from is not None
            appended = len(manager.sequences(group))
            self._observe()
            self._totals["appended_tokens"] += appended
            self._totals["allocations"] += taken
            self._totals["copies"] += copied
            events.append(
                {
                    "event": "decode",
                    "group": group,
                    "tokens": appended,
                    "new_blocks": taken,
                    "copies": copied,
                }
            )
            self._finish(group, events)
        return preempted

    def _swap_in(self, events: list[dict[str, object]]) -> None:
        while self._swapped:
            group = self._swapped[0]
            if not self._fits(group):
                return
            pairs = self.manager.swap_in(group)
            self._observe()
            self._swapped.pop(0)
            insort(self._running, group, key=self._rank.__getitem__)
            self._totals["swap_ins"] += 1
            self._totals["swapped_in_blocks"] += len(pairs)
            events.append(
                {"event": "swap_in", "group": group, "pairs": [list(p) for p in pairs]}
            )

    def _admit(self, events: list[dict[str, object]]) -> None:
        manager = self.manager
        while self._waiting:
            group = self._waiting[0]
            request = self._requests[group]
            if request.arrival > self.step_count or not self._fits(group):
                return
            self._waiting.pop(0)
            if group in manager.groups():
                (name,) = manager.sequences(group)
                blocks = manager.restore(group)
                self._totals["recomputed_tokens"] += manager.length(name)
                kind = "restore"
            else:
                blocks = manager.admit(group, request.prompt, request.sequences)
                self._totals["admissions"] += 1
                kind = "admit"
            self._observe()
            insort(self._running, group, key=self._rank.__getitem__)
            events.append({"event": kind, "group": group, "blocks": list(blocks)})

    def _preempt(self, group: str, events: list[dict[str, object]]) -> None:
        manager = self.manager
        self._running.remove(group)
        if self.mode == RECOMPUTE and len(manager.sequences(group)) == 1:
            freed = manager.evict(group)
            insort(self._waiting, group, key=self._rank.__getitem__)
            self._totals["recomputes"] += 1
            events.append(
                {
                    "event": "preempt",
                    "group": group,
                    "mode": RECOMPUTE,
                    "blocks": list(freed),
                }
            )
            return
        pairs = manager.swap_out(group)
        self._observe()
        insort(self._swapped, group, key=self._rank.__getitem__)
        self._totals["swap_outs"] += 1
        self._totals["swapped_out_blocks"] += len(pairs)
        events.append(
            {
                "event": "preempt",
                "group": group,
                "mode": SWAP,
                "pairs": [list(pair) for pair in pairs],
            }
        )

    def _finish(self, group: str, events: list[dict[str, object]]) -> None:
        manager = self.manager
        request = self._requests[group]
        for name in manager.sequences(group):
            output = self._outputs[name]
            if self._next[name] != len(output):
                continue
            if manager.tokens(name) != request.prompt + output:
                raise SchedulerError(f"sequence {name} reads back other tokens")
            self._totals["verified_sequences"] += 1
            freed = manager.free(name)
            events.append({"event": "finish", "sequence": name, "freed": list(freed)})
        if group not in manager.groups():
            self._running.remove(group)

    def _observe(self) -> None:
        """Raise the peaks to the pools as they are after an operation."""

        totals = self._totals
        totals["peak_gpu_blocks"] = max(
            totals["peak_gpu_blocks"], self.manager.used_gpu_blocks
        )
        totals["peak_cpu_blocks"] = max(
            totals["peak_cpu_blocks"], self.manager.used_cpu_blocks
        )

    def _fits(self, group: str) -> bool:
        manager = self.manager
        if group in manager.groups():
            where = manager.location(group)
            if where not in (CPU, WAITING):
                raise SchedulerError(f"group {group} is already on the GPU")
            need = manager.restore_need(group) + len(manager.sequences(group))
        else:
            request = self._requests[group]
            need = blocks_for(len(request.prompt), manager.block_size) + len(
                request.outputs
            )
        return need <= manager.free_gpu_blocks
