"""The signal and the thresholds of an autoscaler.

An autoscaler of this lab looks at the fleet at each check. It reads one
signal per provisioned replica, where a provisioned replica serves or warms
up and is not draining:

- ``queue`` is the count of requests in the system, the waiting ones and
  the ones in service, over the provisioned replicas,
- ``busy`` is the count of replicas in service, over the provisioned
  replicas, so it is the utilization at the check.

A signal above the ``up`` threshold asks for one more replica, and a signal
below the ``down`` threshold asks for one replica less. Each number is an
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
