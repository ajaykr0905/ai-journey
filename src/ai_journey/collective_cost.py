"""Alpha-beta time of each simulated all-reduce, from closed forms of its counts.

Each closed form is read off the schedules of ``collective_ring``,
``collective_tree`` and ``collective_double_tree``. The tests hold each form
equal to the counts of every schedule for n = 2 to 16, 32 and 64 and ragged
buffers of S elements of e bytes:

* ring: 2(n - 1) steps and 2(n - 1) ceil(S / n) e critical path bytes;
* tree: 2L steps and 2 F(n) S e critical path bytes;
* double tree: 2L steps and 2 F(n) ceil(S / 2) e critical path bytes.

Here L = ceil(log2 n), and F(n) adds, over the levels of NCCL's tree, the most
children of one rank on that level. The root has one child, and every lower
level has a rank with two children, except that the child of the root has one
child when n - 1 is a power of two and n >= 3. So F(n) = 2L - 1, or 2L - 2 in
that case. The time of a schedule is

    time = steps x alpha + critical path bytes x beta.

For a message of M bytes that 2n elements divide, the critical path bytes are
c x M, with c = 2(n - 1) / n for the ring, 2 F(n) for the tree and F(n) for
the double tree. nccl-tests derives 2(n - 1) / n x M as the least that a rank
moves: each element needs 2(n - 1) transfers, spread over n ranks. The ring
reaches that bound, so it is bandwidth-optimal. The trees take 2L steps
against 2(n - 1), so their alpha term grows with log2 n, not with n, and they
win below the crossover size

    M* = (ring steps - tree steps) x alpha / ((c_tree - c_ring) x beta).

This module models time only. Nothing here runs or times a collective.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .collective_schedule import (
    MAX_ELEMENT_BYTES,
    MAX_ELEMENTS,
    CollectiveError,
    require_int,
)
from .collective_tree import ceil_log2
from .matmul_model_traffic import ratio_mapping

ALGORITHMS = ("ring", "tree", "double_tree")
TREE_ALGORITHMS = ("tree", "double_tree")
CROSSOVER_KINDS = ("crossover", "ring_never_slower", "equal")
MAX_MODEL_RANKS = 1 << 16
MICROSECOND = Fraction(1, 10**6)
GIGA = 10**9


def _algorithm(value: object) -> str:
    if value not in ALGORITHMS:
        raise CollectiveError(f"algorithm must be one of {ALGORITHMS}")
    return value


def _ranks(value: object) -> int:
    return require_int(value, "ranks", 2, MAX_MODEL_RANKS)


def _positive_fraction(value: object, name: str) -> Fraction:
    if type(value) is not Fraction or value <= 0:
        raise CollectiveError(f"{name} must be a positive Fraction")
    return value


def fanout_sum(ranks: int) -> int:
    """Return F(n): 2L - 1, or 2L - 2 when n - 1 is a power of two and n >= 3."""

    _ranks(ranks)
    levels = ceil_log2(ranks)
    single_below_root = ranks >= 3 and (ranks - 1) & (ranks - 2) == 0
    return 2 * levels - 1 - single_below_root


def latency_steps(algorithm: str, ranks: int) -> int:
    """Return the steps, the alpha coefficient, of one algorithm."""

    _algorithm(algorithm)
    _ranks(ranks)
    return 2 * (ranks - 1) if algorithm == "ring" else 2 * ceil_log2(ranks)


def bandwidth_coefficient(algorithm: str, ranks: int) -> Fraction:
    """Return critical path bytes per message byte when 2n elements divide S."""

    _algorithm(algorithm)
    _ranks(ranks)
    if algorithm == "ring":
        return Fraction(2 * (ranks - 1), ranks)
    return Fraction(fanout_sum(ranks) * (2 if algorithm == "tree" else 1))


def lower_bound_bytes(ranks: int, elements: int, element_bytes: int) -> int:
    """Return the nccl-tests bound: ceil(2(n - 1) S / n) elements, in bytes."""

    _ranks(ranks)
    require_int(elements, "elements", 1, MAX_ELEMENTS)
    require_int(element_bytes, "element_bytes", 1, MAX_ELEMENT_BYTES)
    return -(-2 * (ranks - 1) * elements // ranks) * element_bytes


@dataclass(frozen=True)
class AlphaBeta:
    """A per-step latency in seconds and a time per byte on one path, in seconds."""

    alpha_seconds: Fraction
    beta_seconds_per_byte: Fraction

    def __post_init__(self) -> None:
        _positive_fraction(self.alpha_seconds, "alpha_seconds")
        _positive_fraction(self.beta_seconds_per_byte, "beta_seconds_per_byte")

    @classmethod
    def from_link(
        cls, latency_microseconds: Fraction, gigabytes_per_second: Fraction
    ) -> AlphaBeta:
        """Build alpha from microseconds and beta from GB/s, with 1 GB = 10**9 bytes."""

        latency = _positive_fraction(latency_microseconds, "latency_microseconds")
        rate = _positive_fraction(gigabytes_per_second, "gigabytes_per_second")
        return cls(latency * MICROSECOND, 1 / (rate * GIGA))

    @property
    def alpha_over_beta_bytes(self) -> Fraction:
        """The message size in bytes whose beta term equals one alpha."""

        return self.alpha_seconds / self.beta_seconds_per_byte

    def to_mapping(self) -> dict[str, object]:
        return {
            "alpha_seconds": ratio_mapping(self.alpha_seconds),
            "beta_seconds_per_byte": ratio_mapping(self.beta_seconds_per_byte),
        }


@dataclass(frozen=True)
class CostCounts:
    """The closed-form steps and critical path bytes of one schedule."""

    algorithm: str
    ranks: int
    elements: int
    element_bytes: int
    steps: int
    critical_bytes: int

    def seconds(self, model: AlphaBeta) -> Fraction:
        """Return steps x alpha + critical path bytes x beta."""

        if type(model) is not AlphaBeta:
            raise TypeError("model must be AlphaBeta")
        return (
            self.steps * model.alpha_seconds
            + self.critical_bytes * model.beta_seconds_per_byte
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "ranks": self.ranks,
            "elements": self.elements,
            "element_bytes": self.element_bytes,
            "steps": self.steps,
            "critical_bytes": self.critical_bytes,
        }


def cost_counts(
    algorithm: str, ranks: int, elements: int, element_bytes: int = 4
) -> CostCounts:
    """Return the steps and critical path bytes of a schedule by closed form."""

    _algorithm(algorithm)
    _ranks(ranks)
    require_int(elements, "elements", 1, MAX_ELEMENTS)
    require_int(element_bytes, "element_bytes", 1, MAX_ELEMENT_BYTES)
    if algorithm == "ring":
        critical = 2 * (ranks - 1) * -(-elements // ranks)
    elif algorithm == "tree":
        critical = 2 * fanout_sum(ranks) * elements
    else:
        critical = 2 * fanout_sum(ranks) * -(-elements // 2)
    return CostCounts(
        algorithm=algorithm,
        ranks=ranks,
        elements=elements,
        element_bytes=element_bytes,
        steps=latency_steps(algorithm, ranks),
        critical_bytes=critical * element_bytes,
    )


@dataclass(frozen=True)
class Crossover:
    """Where a tree and the ring take equal time, for one n, alpha and beta."""

    ranks: int
    tree_algorithm: str
    kind: str
    message_bytes: Fraction | None

    def __post_init__(self) -> None:
        _ranks(self.ranks)
        if self.tree_algorithm not in TREE_ALGORITHMS:
            raise CollectiveError(f"tree_algorithm must be one of {TREE_ALGORITHMS}")
        if self.kind not in CROSSOVER_KINDS:
            raise CollectiveError(f"kind must be one of {CROSSOVER_KINDS}")
        if (self.kind == "crossover") != (type(self.message_bytes) is Fraction):
            raise CollectiveError("only a crossover has a message size")

    def to_mapping(self) -> dict[str, object]:
        return {
            "ranks": self.ranks,
            "tree_algorithm": self.tree_algorithm,
            "kind": self.kind,
            "message_bytes": None
            if self.message_bytes is None
            else ratio_mapping(self.message_bytes),
        }


def crossover(
    ranks: int, model: AlphaBeta, tree_algorithm: str = "double_tree"
) -> Crossover:
    """Return the message size below which a tree is faster than the ring.

    The sizes come from the coefficients for messages that 2n elements
    divide. For n = 2 the double tree and the ring have equal counts, and for
    n = 3 the ring takes as few steps as a tree, so neither has a crossover.
    """

    if type(model) is not AlphaBeta:
        raise TypeError("model must be AlphaBeta")
    if tree_algorithm not in TREE_ALGORITHMS:
        raise CollectiveError(f"tree_algorithm must be one of {TREE_ALGORITHMS}")
    saved_steps = latency_steps("ring", ranks) - latency_steps(tree_algorithm, ranks)
    extra_bytes = bandwidth_coefficient(tree_algorithm, ranks) - bandwidth_coefficient(
        "ring", ranks
    )
    if saved_steps == 0 and extra_bytes == 0:
        return Crossover(ranks, tree_algorithm, "equal", None)
    if saved_steps <= 0:
        return Crossover(ranks, tree_algorithm, "ring_never_slower", None)
    if extra_bytes <= 0:
        raise CollectiveError("a tree with fewer steps must move more bytes")
    return Crossover(
        ranks,
        tree_algorithm,
        "crossover",
        saved_steps * model.alpha_seconds / (extra_bytes * model.beta_seconds_per_byte),
    )
