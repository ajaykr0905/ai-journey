"""The signal and the thresholds of an autoscaler.

An autoscaler of this lab looks at the fleet at each check. It reads one
signal per provisioned replica, where a provisioned replica serves or warms
up and is not draining:

- ``queue`` is the count of requests in the system, the waiting ones and
  the ones in service, over the provisioned replicas,
- ``busy`` is the count of replicas in service, over the provisioned
  replicas, so it is the utilization at the check.

A signal above the ``up`` threshold asks for one more replica, and a signal
below the ``down`` threshold asks for one replica less. The limits keep the
provisioned count in ``[min, max]``, and the cooldown keeps a new scale
event at least ``cooldown_ns`` after the one before it, so that a noisy
signal does not add and remove replicas at each check. Each number is an
exact fraction. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .dispatch_config import NAME
from .dispatch_draws import DispatchError

SIGNALS = ("queue", "busy")
SIGNAL_RULE = (
    "at a check, the provisioned replicas are the ones that serve or warm up "
    "and do not drain; the queue signal is (waiting + in service) / "
    "provisioned and the busy signal is (replicas in service) / provisioned; "
    "a signal above up asks for one replica more and a signal below down "
    "asks for one replica less"
)
LIMITS_RULE = (
    "a check runs at each time k * interval_ns for k >= 1; a move goes only "
    "when min <= provisioned + move <= max and the check is at least "
    "cooldown_ns after the last scale event, if there is one"
)


@dataclass(frozen=True)
class Autoscaler:
    """A named signal with its two thresholds."""

    name: str
    signal: str
    up: Fraction
    down: Fraction


def checked_autoscaler(
    name: object, signal: object, up: object, down: object
) -> Autoscaler:
    """An autoscaler, after a check of its name, signal and thresholds."""

    if type(name) is not str or NAME.match(name) is None:
        raise DispatchError("an autoscaler name must be a lowercase slug")
    if signal not in SIGNALS:
        raise DispatchError(f"the signal must be one of {SIGNALS}")
    if type(up) is not Fraction or type(down) is not Fraction:
        raise DispatchError("the thresholds must be Fractions")
    if not 0 <= down < up:
        raise DispatchError("the thresholds must satisfy 0 <= down < up")
    if signal == "busy" and up > 1:
        raise DispatchError("the busy signal needs up <= 1")
    return Autoscaler(name, signal, up, down)


def signal_value(
    autoscaler: Autoscaler, in_system: int, in_service: int, provisioned: int
) -> Fraction:
    """The signal of ``autoscaler`` per provisioned replica."""

    if provisioned < 1:
        raise DispatchError("a check needs at least one provisioned replica")
    if autoscaler.signal == "queue":
        return Fraction(in_system, provisioned)
    return Fraction(in_service, provisioned)


def wanted(autoscaler: Autoscaler, value: Fraction) -> int:
    """The move that the signal asks for: 1, -1 or 0."""

    if value > autoscaler.up:
        return 1
    if value < autoscaler.down:
        return -1
    return 0


@dataclass(frozen=True)
class Limits:
    """The check interval, the cooldown and the bounds of the fleet."""

    interval_ns: int
    cooldown_ns: int
    min_replicas: int
    max_replicas: int


def checked_limits(
    interval_ns: object, cooldown_ns: object, low: object, high: object
) -> Limits:
    """The limits, after a check of each field."""

    for value in (interval_ns, cooldown_ns, low, high):
        if type(value) is not int:
            raise DispatchError("each limit must be an integer")
    if interval_ns < 1 or cooldown_ns < 0:
        raise DispatchError("the interval must be >= 1 and the cooldown >= 0")
    if not 1 <= low <= high <= 64:
        raise DispatchError("the bounds must satisfy 1 <= min <= max <= 64")
    return Limits(interval_ns, cooldown_ns, low, high)


def decide(
    autoscaler: Autoscaler,
    limits: Limits,
    value: Fraction,
    provisioned: int,
    now: int,
    last_event: int | None,
) -> int:
    """The move of one check after the bounds and the cooldown: 1, -1 or 0."""

    move = wanted(autoscaler, value)
    if not limits.min_replicas <= provisioned + move <= limits.max_replicas:
        return 0
    if last_event is not None and now - last_event < limits.cooldown_ns:
        return 0
    return move
