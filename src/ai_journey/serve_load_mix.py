"""The seeded request mix and the closed-loop schedule of the Day 87 test.

Each prompt length, output length and prompt token is one SHA-256 draw over
the seed, the request index and a field name. The mix is thus a pure
function of the config, and the verifier draws it again without torch.

The schedule keeps ``B`` requests in flight, as ``vllm bench serve
--max-concurrency B`` does: the first ``B`` requests start at once, and
each later request starts when an earlier one returns its last token. The
engine then admits it in the next tick. Every request generates exactly
its declared output length, as the ``--ignore-eos`` flag of that tool
does, so the schedule is fixed before the run.

The tick rules come from the Day 61 scheduler
``inference_batching.simulate_continuous_batching``: a request that a tick
admits produces its first token in that tick, each running request
produces one token in each tick, and a request leaves at the end of the
tick of its last token. Every arrival is at tick 0, and the token budget
of a slot holds the longest prompt and output, so only the batch size
limits admission. Nothing here imports torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .inference_batching import (
    InferenceRequest,
    simulate_continuous_batching,
    summarize_batch_timing,
)
from .inference_kv import InferenceCapacityError
from .memory_access_plan import canonical_json_bytes
from .serve_load_config import MAX_BATCH, ServeLoadConfig, ServeLoadError

DRAW_RULE = (
    "value = low + (the first 8 bytes of SHA-256(f'{seed}:{index}:{field}'), "
    "a big-endian integer) mod (high - low + 1); fields prompt_tokens, "
    "output_tokens and token-{position}"
)
SCHEDULE_RULE = (
    "closed loop at concurrency B: the first B requests start at tick 0; a "
    "request starts at the end of the tick in which an earlier request returns "
    "its last token, and the next tick admits it; a tick runs one decode step "
    "for the running requests, then one prefill for the admitted ones, and "
    "returns one token for each of them; ticks follow "
    "inference_batching.simulate_continuous_batching with every arrival at "
    "tick 0 and max_resident_tokens = B * slot_tokens"
)
SLOT_RULE = (
    "an admitted request takes the lowest free slot, in admission order; a "
    "slot is free again after the tick of the last token of its request"
)


def draw(seed: int, index: int, field: str, low: int, high: int) -> int:
    """Return one integer in [low, high] from a SHA-256 draw."""

    material = f"{seed}:{index}:{field}".encode("ascii")
    value = int.from_bytes(sha256(material).digest()[:8], "big")
    return low + value % (high - low + 1)


@dataclass(frozen=True)
class LoadRequest:
    """One request of the mix: its prompt tokens and its output length."""

    index: int
    prompt: tuple[int, ...]
    output_tokens: int

    @property
    def request_id(self) -> str:
        """A zero-padded id, so the scheduler's id order is the mix order."""

        return f"r{self.index:03d}"

    def to_mapping(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "prompt": list(self.prompt),
            "output_tokens": self.output_tokens,
        }


def build_mix(config: ServeLoadConfig) -> tuple[LoadRequest, ...]:
    """Draw every request of the declared mix."""

    if not isinstance(config, ServeLoadConfig):
        raise TypeError("config must be a ServeLoadConfig")
    spec = config.requests
    vocab = config.model.vocab_size
    requests = []
    for index in range(spec.count):
        length = draw(
            spec.seed,
            index,
            "prompt_tokens",
            spec.min_prompt_tokens,
            spec.max_prompt_tokens,
        )
        output = draw(
            spec.seed,
            index,
            "output_tokens",
            spec.min_output_tokens,
            spec.max_output_tokens,
        )
        prompt = tuple(
            draw(spec.seed, index, f"token-{position}", 0, vocab - 1)
            for position in range(length)
        )
        requests.append(LoadRequest(index, prompt, output))
    return tuple(requests)


def mix_sha256(requests: tuple[LoadRequest, ...]) -> str:
    """SHA-256 of the canonical JSON list of every request."""

    return sha256(
        canonical_json_bytes([request.to_mapping() for request in requests])
    ).hexdigest()


@dataclass(frozen=True)
class Tick:
    """One engine tick: the requests it decodes, admits and finishes."""

    index: int
    decoded: tuple[int, ...]
    admitted: tuple[int, ...]
    completed: tuple[int, ...]

    @property
    def kind(self) -> str:
        """``decode``, ``prefill`` or ``mixed``: which work the tick runs."""

        if not self.admitted:
            return "decode"
        return "mixed" if self.decoded else "prefill"


@dataclass(frozen=True)
class Schedule:
    """The ticks of one batch size, and each request's ticks and slot."""

    batch_size: int
    ticks: tuple[Tick, ...]
    admitted_tick: tuple[int, ...]
    completed_tick: tuple[int, ...]
    slots: tuple[int, ...]

    @property
    def total_tokens(self) -> int:
        """Output tokens of the whole mix: one for each request in each tick."""

        return sum(len(tick.decoded) + len(tick.admitted) for tick in self.ticks)


def closed_loop_schedule(
    requests: tuple[LoadRequest, ...], batch_size: int, slot_tokens: int
) -> Schedule:
    """Schedule the mix at concurrency ``batch_size`` with the Day 61 rules."""

    if (
        type(requests) is not tuple
        or not requests
        or not all(isinstance(request, LoadRequest) for request in requests)
        or [request.index for request in requests] != list(range(len(requests)))
    ):
        raise ServeLoadError("requests must be the mix, in index order")
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH:
        raise ServeLoadError(f"batch_size must be an integer in [1, {MAX_BATCH}]")
    if type(slot_tokens) is not int or slot_tokens < 2:
        raise ServeLoadError("slot_tokens must be an integer of at least 2")
    queued = tuple(
        InferenceRequest(
            request.request_id, 0, len(request.prompt), request.output_tokens
        )
        for request in requests
    )
    try:
        steps = simulate_continuous_batching(
            queued,
            max_batch_size=batch_size,
            max_resident_tokens=batch_size * slot_tokens,
        )
        timings = summarize_batch_timing(queued, steps)
    except InferenceCapacityError as error:
        raise ServeLoadError(str(error)) from error
    position = {request.request_id: request.index for request in requests}
    ticks = []
    for step in steps:
        admitted = tuple(position[name] for name in step.admitted)
        decoded = tuple(
            position[name] for name in step.decode if name not in step.admitted
        )
        completed = tuple(position[name] for name in step.completed)
        ticks.append(Tick(step.tick, decoded, admitted, completed))
    admitted_tick = tuple(timing.admitted_tick for timing in timings)
    completed_tick = tuple(timing.completed_tick for timing in timings)
    for request in requests:
        index = request.index
        if completed_tick[index] - admitted_tick[index] + 1 != request.output_tokens:
            raise ServeLoadError("a request must return one token in each tick")
    free = list(range(batch_size))
    slots = [-1] * len(requests)
    for tick in ticks:
        for index in tick.admitted:
            slots[index] = free.pop(0)
        for index in tick.completed:
            free.append(slots[index])
        free.sort()
    return Schedule(
        batch_size, tuple(ticks), admitted_tick, completed_tick, tuple(slots)
    )


def resident_tokens(
    requests: tuple[LoadRequest, ...], schedule: Schedule
) -> tuple[int, ...]:
    """KV entries that the running requests hold at the end of each tick.

    After ``g`` output tokens a request holds its prompt and ``g - 1`` of
    them, since the newest token has not run through the model yet. A
    request that finishes in a tick still holds its entries at its end.
    """

    totals = []
    for tick in schedule.ticks:
        total = 0
        for request in requests:
            first = schedule.admitted_tick[request.index]
            if first <= tick.index <= schedule.completed_tick[request.index]:
                total += len(request.prompt) + tick.index - first
        totals.append(total)
    return tuple(totals)
