"""The closed-loop scheduler of one pass, with or without the radix tree.

Every request waits in one queue from the start, in workload order. The
engine keeps ``B`` slots, and each tick follows the Day 87 tick rules of
``serve_load_mix``: the requests that run before the tick decode one token,
the tick admits new requests into the free slots and prefills them, and a
request leaves at the end of the tick of its last token. So its slot is
free in the next tick. A chat turn is ready only in the tick after the turn
before it returned its last token.

The three modes differ only in the order of admission and in the tree:

- ``no-reuse``: first come, first served, and no tree. Each prefill
  computes the whole prompt;
- ``reuse-fcfs``: the same order. Each admitted prompt takes the longest
  prefix that the tree holds, at most all its tokens but the last, so the
  prefill computes at least the token that gives the first output;
- ``reuse-lpm``: the ready requests go in order of the longest prefix that
  the tree holds, longest first, and then in queue order. The SGLang paper
  calls this order longest-shared-prefix-first.

At the end of each tick, the tree takes the prompt of each admitted request,
in admission order, and then the prompt and output of each finished
request, but for its last token, which never ran through the model. The
schedule of a pass is a pure function of the prompts and the outputs, so
``plan_pass`` replays it with token counts in place of KV, and the
verifier replays it with code of its own. Nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .radix_serve_config import MODES, RadixServeError
from .radix_serve_tree import LengthPayloads, RadixTree
from .radix_serve_workload import BuiltWorkload, ServedRequest
from .serve_load_config import MAX_BATCH
from .serve_load_mix import Schedule, Tick

ORDER_RULE = (
    "no-reuse and reuse-fcfs admit the ready requests in queue order; reuse-lpm "
    "admits them in order of tree.longest_prefix(prompt[:-1]), longest first, "
    "then in queue order; a chat turn is ready in the tick after its previous "
    "turn returns its last token"
)
TICK_RULE = (
    "a tick decodes the requests that ran before it, then admits ready "
    "requests into the lowest free slots and prefills each prompt from its "
    "hit on; at its end the tree inserts each admitted prompt, in admission "
    "order, then each finished prompt and output but for its last token, "
    "in request order; a hit is tree.match(prompt[:-1])"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RadixServeError(message)


@dataclass(frozen=True)
class Admission:
    """One admitted request: its slot, its hit and the payloads of the hit."""

    request: int
    slot: int
    hit_tokens: int
    segments: tuple[tuple[int, object], ...]


class ClosedLoop:
    """The queue, the slots and the tree of one pass, tick by tick."""

    def __init__(
        self,
        requests: tuple[ServedRequest, ...],
        batch_size: int,
        mode: str,
        tree: RadixTree | None,
    ) -> None:
        _require(
            type(requests) is tuple
            and bool(requests)
            and [request.index for request in requests] == list(range(len(requests))),
            "requests must be one workload, in index order",
        )
        _require(
            type(batch_size) is int and 1 <= batch_size <= MAX_BATCH,
            f"batch_size must be an integer in [1, {MAX_BATCH}]",
        )
        _require(mode in MODES, f"mode must be one of {MODES}")
        _require(
            (tree is None) == (mode == "no-reuse"),
            "the reuse modes need a tree, and no-reuse needs none",
        )
        count = len(requests)
        self.requests = requests
        self.batch_size = batch_size
        self.mode = mode
        self.tree = tree
        self.waiting = list(range(count))
        self.running: list[int] = []
        self.finished: set[int] = set()
        self.free = list(range(batch_size))
        self.slots = [-1] * count
        self.hits = [0] * count
        self.admitted_tick = [-1] * count
        self.completed_tick = [-1] * count
        self.ticks: list[Tick] = []
        self.prefill_tokens: list[int] = []
        self.cached_tokens: list[int] = []
        self._decoded: tuple[int, ...] = ()
        self._admissions: tuple[Admission, ...] = ()

    @property
    def done(self) -> bool:
        return not self.waiting and not self.running

    def _ready(self) -> list[int]:
        ready = [
            index
            for index in self.waiting
            if self.requests[index].after is None
            or self.requests[index].after in self.finished
        ]
        if self.mode == "reuse-lpm":
            tree = self.tree
            ready.sort(
                key=lambda index: -tree.longest_prefix(self.requests[index].prompt[:-1])
            )
        return ready

    def begin(self) -> tuple[tuple[int, ...], tuple[Admission, ...]]:
        """Pick the work of the next tick: who decodes and who is admitted."""

        _require(not self.done, "the pass has no more work")
        decoded = tuple(sorted(self.running))
        chosen = self._ready()[: len(self.free)]
        _require(bool(decoded or chosen), "no request can run: the pass is stuck")
        self.free.sort()
        admissions = []
        for index in chosen:
            slot = self.free.pop(0)
            prompt = self.requests[index].prompt
            if self.tree is None:
                hit, segments = 0, ()
            else:
                found = self.tree.match(prompt[:-1])
                hit, segments = found.length, found.segments
            self.slots[index] = slot
            self.hits[index] = hit
            self.admitted_tick[index] = len(self.ticks)
            admissions.append(Admission(index, slot, hit, segments))
        taken = set(chosen)
        self.waiting = [index for index in self.waiting if index not in taken]
        self.running.extend(chosen)
        self._decoded = decoded
        self._admissions = tuple(admissions)
        return decoded, self._admissions

    def end(
        self,
        outputs: Sequence[Sequence[int]],
        source: Callable[[int, int, int], object],
    ) -> tuple[int, ...]:
        """Insert the tick's prompts and finished sequences; free finished slots.

        ``outputs[i]`` holds the tokens that request ``i`` returned before
        this tick, and ``source(slot, start, stop)`` gives the KV of the
        tokens from ``start`` to ``stop`` in that slot.
        """

        tick = len(self.ticks)
        requests = self.requests
        completed = tuple(
            sorted(
                index
                for index in self.running
                if tick - self.admitted_tick[index] + 1 == requests[index].output_tokens
            )
        )
        if self.tree is not None:
            for admission in self._admissions:
                slot = admission.slot
                self.tree.insert(
                    requests[admission.request].prompt,
                    lambda start, stop, slot=slot: source(slot, start, stop),
                )
            for index in completed:
                request = requests[index]
                produced = tuple(outputs[index][: request.output_tokens - 1])
                _require(
                    len(produced) == request.output_tokens - 1,
                    f"{request.request_id} finished before its outputs arrived",
                )
                slot = self.slots[index]
                self.tree.insert(
                    request.prompt + produced,
                    lambda start, stop, slot=slot: source(slot, start, stop),
                )
        for index in completed:
            self.running.remove(index)
            self.free.append(self.slots[index])
            self.finished.add(index)
            self.completed_tick[index] = tick
        admitted = tuple(admission.request for admission in self._admissions)
        self.ticks.append(Tick(tick, self._decoded, admitted, completed))
        self.prefill_tokens.append(
            sum(
                len(requests[admission.request].prompt) - admission.hit_tokens
                for admission in self._admissions
            )
        )
        self.cached_tokens.append(0 if self.tree is None else self.tree.cached_tokens)
        return completed

    def schedule(self) -> Schedule:
        """The Day 87 schedule record of a finished pass, for its metric code."""

        _require(self.done, "the pass has not finished")
        return Schedule(
            self.batch_size,
            tuple(self.ticks),
            tuple(self.admitted_tick),
            tuple(self.completed_tick),
            tuple(self.slots),
        )


@dataclass(frozen=True)
class PassPlan:
    """What one pass must do: its schedule, its hits and its tree counts."""

    workload: str
    mode: str
    batch_size: int
    schedule: Schedule
    hit_tokens: tuple[int, ...]
    tick_prefill_tokens: tuple[int, ...]
    tick_cached_tokens: tuple[int, ...]
    inserted_tokens: int
    evicted_tokens: int

    @property
    def prompt_tokens(self) -> int:
        return sum(self.tick_prefill_tokens) + sum(self.hit_tokens)

    def to_mapping(self) -> dict[str, object]:
        """The counts that a report keeps and the verifier rebuilds."""

        hits = sum(self.hit_tokens)
        return {
            "ticks": len(self.schedule.ticks),
            "prompt_tokens": self.prompt_tokens,
            "hit_tokens": hits,
            "computed_prefill_tokens": sum(self.tick_prefill_tokens),
            "requests_with_hits": sum(1 for hit in self.hit_tokens if hit),
            "inserted_tokens": self.inserted_tokens,
            "evicted_tokens": self.evicted_tokens,
            "peak_cached_tokens": max(self.tick_cached_tokens),
            "final_cached_tokens": self.tick_cached_tokens[-1],
        }


def new_tree(mode: str, capacity_tokens: int, payloads: object) -> RadixTree | None:
    """The tree of one pass: none without reuse, else an empty one."""

    _require(mode in MODES, f"mode must be one of {MODES}")
    return None if mode == "no-reuse" else RadixTree(capacity_tokens, payloads)


def plan_pass(
    workload: BuiltWorkload, batch_size: int, mode: str, capacity_tokens: int
) -> PassPlan:
    """Replay one pass with token counts in place of KV."""

    if not isinstance(workload, BuiltWorkload):
        raise TypeError("workload must be a BuiltWorkload")
    tree = new_tree(mode, capacity_tokens, LengthPayloads())
    loop = ClosedLoop(workload.requests, batch_size, mode, tree)
    while not loop.done:
        loop.begin()
        loop.end(workload.outputs, lambda slot, start, stop: stop - start)
    inserted = evicted = 0
    if tree is not None:
        tree.check()
        inserted, evicted = tree.inserted_tokens, tree.evicted_tokens
        tree.clear()
    return PassPlan(
        workload=workload.name,
        mode=mode,
        batch_size=batch_size,
        schedule=loop.schedule(),
        hit_tokens=tuple(loop.hits),
        tick_prefill_tokens=tuple(loop.prefill_tokens),
        tick_cached_tokens=tuple(loop.cached_tokens),
        inserted_tokens=inserted,
        evicted_tokens=evicted,
    )
