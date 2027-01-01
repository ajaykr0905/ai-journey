"""Open-loop arrivals whose rate steps up and later steps down.

The earlier labs hold one arrival rate for the whole run. An autoscaler
exists because the rate changes. This module cuts the run into steps. Each
step has a duration and an offered load ``a``, in replicas: the arrivals
of the step bring ``a`` replicas of work, so a fleet of ``n`` replicas has
the load ``a / n`` in that step.

Time is cut into slots of ``slot_ns`` ns, as in the arrivals lab. A slot in
a step with the offered load ``a`` holds an arrival with the probability
``p = a * slot_ns / mean(S)``, with the same SHA-256 draw of the slot as
the arrivals lab. Each step boundary is a whole number of slots. Nothing
here imports torch or numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .arrivals_draws import slot_has_arrival
from .dispatch_draws import DispatchError

STEP_RULE = (
    "the run is cut into steps, each with duration_ns and an offered load a "
    "in replicas; slot s covers the time s * slot_ns and lies in the step "
    "whose span holds that time; its probability is p = a * slot_ns / "
    "mean(S) of the recorded samples, and it holds an arrival by the slot "
    "draw of the arrivals rule; the step up is the start of the first step "
    "with a larger load than the step before it"
)
MAX_SLOTS = 1_000_000


@dataclass(frozen=True)
class Step:
    """A span of the run with one offered load."""

    duration_ns: int
    offered: Fraction


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DispatchError(message)


def checked_steps(steps: Sequence[Step], slot_ns: int) -> tuple[Step, ...]:
    """The steps, after a check of each duration, each load and the step up."""

    _require(type(slot_ns) is int and slot_ns >= 1, "slot_ns must be an integer >= 1")
    _require(2 <= len(steps) <= 8, "a schedule must have 2 to 8 steps")
    for step in steps:
        _require(
            type(step.duration_ns) is int
            and step.duration_ns > 0
            and step.duration_ns % slot_ns == 0,
            "each step duration must be a positive multiple of slot_ns",
        )
        _require(
            type(step.offered) is Fraction and step.offered > 0,
            "each offered load must be a positive Fraction",
        )
    _require(
        sum(step.duration_ns for step in steps) // slot_ns <= MAX_SLOTS,
        f"a schedule must have at most {MAX_SLOTS} slots",
    )
    step_up_ns(steps)
    return tuple(steps)


def starts(steps: Sequence[Step]) -> tuple[int, ...]:
    """The start time in ns of each step."""

    found, time = [], 0
    for step in steps:
        found.append(time)
        time += step.duration_ns
    return tuple(found)


def step_up_ns(steps: Sequence[Step]) -> int:
    """The start of the first step with a larger load than the step before."""

    for index in range(1, len(steps)):
        if steps[index].offered > steps[index - 1].offered:
            return starts(steps)[index]
    raise DispatchError("a schedule must have a step up")


def slot_probability(offered: Fraction, slot_ns: int, mean_ns: Fraction) -> Fraction:
    """The slot probability that brings ``offered`` replicas of work."""

    p = offered * slot_ns / mean_ns
    _require(0 < p < 1, f"the offered load {offered} needs p={p}; use a shorter slot")
    return p


def stepped_arrivals(
    seed: int, steps: Sequence[Step], slot_ns: int, samples: Sequence[int]
) -> tuple[int, ...]:
    """The arrival times in ns of each step, in time order."""

    steps = checked_steps(steps, slot_ns)
    _require(len(samples) > 0, "the service samples must not be empty")
    mean_ns = Fraction(sum(samples), len(samples))
    times, slot = [], 0
    for step in steps:
        p = slot_probability(step.offered, slot_ns, mean_ns)
        for _ in range(step.duration_ns // slot_ns):
            if slot_has_arrival(seed, slot, p):
                times.append(slot * slot_ns)
            slot += 1
    return tuple(times)
