"""Ring all-reduce: a reduce-scatter, then an all-gather, one chunk per rank per step.

The buffer splits into n chunks by ``partition``, so a ragged buffer gives
chunks whose sizes differ by one. In every step, rank r sends one chunk to
rank (r + 1) mod n:

* reduce-scatter step s, for s = 0 to n - 2: rank r sends chunk (r - s) mod n,
  and the receiver adds it. After n - 1 steps, rank r holds the full sum of
  chunk (r + 1) mod n.
* all-gather step s: rank r sends chunk (r + 1 - s) mod n, and the receiver
  writes it over its own copy. After n - 1 more steps, every rank holds every
  summed chunk.

Thus the ring takes 2(n - 1) steps, and in each step every rank sends one
chunk and receives one chunk. Each link carries 2(n - 1) chunks in all.
"""

from __future__ import annotations

from .collective_schedule import Schedule, Step, Transfer, partition, require_shape

ALGORITHM = "ring"
PHASES = ("reduce_scatter", "all_gather")


def ring_schedule(ranks: int, elements: int, element_bytes: int = 4) -> Schedule:
    """Build the 2(n - 1) steps of the ring all-reduce for one buffer."""

    require_shape(ranks, elements, element_bytes)
    chunks = partition(elements, ranks)
    steps = []
    for phase, offset, operation in (
        (PHASES[0], 0, "reduce"),
        (PHASES[1], 1, "copy"),
    ):
        for step in range(ranks - 1):
            transfers = []
            for rank in range(ranks):
                chunk = chunks[(rank + offset - step) % ranks]
                transfers.append(
                    Transfer(
                        source=rank,
                        destination=(rank + 1) % ranks,
                        chunk=chunk.index,
                        start=chunk.start,
                        stop=chunk.stop,
                        operation=operation,
                    )
                )
            steps.append(Step(phase, tuple(transfers)))
    return Schedule(
        algorithm=ALGORITHM,
        ranks=ranks,
        elements=elements,
        element_bytes=element_bytes,
        chunks=chunks,
        steps=tuple(steps),
    )
