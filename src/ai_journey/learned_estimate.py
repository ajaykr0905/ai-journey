"""The per-replica estimates that a load balancer learns from responses.

The balancer of the replica speeds lab knows the factor of each replica.
A real balancer does not. It sees only the responses: each response gives
a value ``v``, for example the work time that the replica reports or the
response time that the balancer measures. The balancer keeps one estimate
``e[r]`` for each replica:

- the first value of a replica sets ``e[r] = v``,
- each later value moves the estimate by ``alpha``: ``e[r] = e[r] +
  round(alpha * (v - e[r]))``, an exponentially weighted moving average
  (EWMA) that rounds half to even, so each estimate is an integer,
- the peak form sets ``e[r] = v`` when ``v > e[r]``, so it follows a slow
  response at once and forgets it at the rate ``alpha``.

A replica with no response yet takes the mean of the known estimates, or 1
when no replica has one, so the balancer treats an unknown replica as an
average one. Exact fractions would need a longer denominator after each
response. The values are about 10**6 ns, so a rounding of 1 ns changes
little. Nothing here imports torch or numpy.
"""

from __future__ import annotations

from fractions import Fraction

from .dispatch_draws import DispatchError
from .dispatch_replicas import checked_replicas

ESTIMATE_RULE = (
    "each replica r keeps an estimate e[r]: its first value v sets e[r] = v, "
    "and each later value sets e[r] = e[r] + round(alpha * (v - e[r])), with "
    "round half to even; the peak form sets e[r] = v when v > e[r]; a replica "
    "with no value takes the mean of the known estimates, or 1 when no replica "
    "has one"
)


class Estimates:
    """One EWMA estimate for each replica, with the peak form as an option."""

    def __init__(self, replicas: int, alpha: Fraction, *, peak: bool = False) -> None:
        if type(alpha) is not Fraction or not 0 < alpha <= 1:
            raise DispatchError("alpha must be a Fraction in (0, 1]")
        self.alpha = alpha
        self.peak = peak
        self._known: list[int | None] = [None] * checked_replicas(replicas)

    def update(self, replica: int, value: int) -> None:
        """Move the estimate of ``replica`` by one response value."""

        if type(replica) is not int or not 0 <= replica < len(self._known):
            raise DispatchError("the replica index is out of range")
        if type(value) is not int or value < 1:
            raise DispatchError("a response value must be an integer >= 1")
        current = self._known[replica]
        if current is None or (self.peak and value > current):
            self._known[replica] = value
        else:
            self._known[replica] = current + round(self.alpha * (value - current))

    def known(self) -> tuple[int | None, ...]:
        """The estimate of each replica, or ``None`` before its first value."""

        return tuple(self._known)

    def values(self) -> tuple[Fraction, ...]:
        """The estimate of each replica, with the prior for an unknown one."""

        found = [value for value in self._known if value is not None]
        prior = Fraction(sum(found), len(found)) if found else Fraction(1)
        return tuple(
            prior if value is None else Fraction(value) for value in self._known
        )
