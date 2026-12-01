"""Fit ``time = a + b*S`` for each world size and compare it with the ring formula.

The model is the one that the nccl-tests performance page states: the time
of an operation is roughly an overhead plus the size over a bandwidth. The
Day 75 ``fit_line`` fits it to the median of each size by weighted least
squares with the weight ``1/median^2``, so each size counts about the same.
An unweighted fit would follow the 64 MiB point and leave the intercept to
its noise, because the sweep spans a factor of 65536 in size.

A textbook ring all-reduce of n ranks sends 2(n-1) messages of S/n bytes
from each rank, so its time is ``2(n-1) alpha + 2(n-1) S / (n B)`` for a
link latency ``alpha`` and a link bandwidth ``B``. Matched to the fit of
one world size, it gives ``alpha = a / (2(n-1))`` and ``B = 2(n-1) / (n b)``,
which is also the asymptotic busbw of the fit. If the formula held on this
host with one alpha and one B, every world size would give the same pair.
The comparison takes the pair of the declared reference world size,
predicts the median of each size of each world, and reports the relative
error. A world agrees when every error is within the declared tolerance.

A negative intercept or slope can come out of a fit that does not hold. It
is reported as fitted, and the quantities that need a positive value are
``null``. Every formula here has one fixed order of operations, so the
verifier gets the same bits with its own code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .gloo_config import GlooAllreduceError
from .gpu_timing_clocks import GpuTimingError
from .gpu_timing_fit import fit_line

FIT_METHOD = (
    "weighted least squares of median_ns = a + b * bytes over the sizes of one "
    "world, with weight 1 / median_ns**2 (relative residuals); every sum is "
    "math.fsum (ai_journey.gpu_timing_fit.fit_line)"
)
RESIDUAL_RULE = "residual = (median_ns - (a + b * bytes)) / median_ns"
RING_FORMULA = (
    "t = 2 (n - 1) alpha + 2 (n - 1) S / (n B); alpha = a / (2 (n - 1)) and "
    "B = 2 (n - 1) / (n b) from the fit of each world"
)
PREDICTION_RULE = (
    "predicted_ns = 2 (n - 1) alpha_ref + 2 (n - 1) bytes / (n B_ref) with the "
    "alpha and B of the reference world; error = (predicted_ns - median_ns) / "
    "median_ns; a world agrees when every |error| <= tolerance"
)
CAN_SAY = (
    "how the median time of this host grows with the message size in each "
    "world, at the recorded load averages",
    "the size at which the fitted fixed part a equals the size part b * S on "
    "this host",
    "where one straight line fails over the sweep: the residuals show it",
    "whether one alpha and one B of the ring formula describe every world size "
    "on this host",
)
CANNOT_SAY = (
    "the latency or bandwidth of any link: all ranks share one CPU, one memory "
    "system and the loopback interface, so b mixes copies, float32 additions, "
    "socket work and scheduling",
    "how NCCL, a GPU, NVLink, NVSwitch or InfiniBand would perform: none of "
    "them ran",
    "which part of a is gloo, Python, the barrier skew or the operating system",
    "the time of a size outside the sweep, or of a run at another load",
    "why the line fails where it fails: the residuals show where, not why",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GlooAllreduceError(message)


@dataclass(frozen=True)
class WorldFit:
    """The fitted line of one world and the ring pair that it implies."""

    world_size: int
    sizes: tuple[int, ...]
    medians: tuple[int, ...]
    intercept_ns: float
    slope_ns_per_byte: float
    max_relative_residual: float

    @property
    def residuals(self) -> tuple[float, ...]:
        a, b = self.intercept_ns, self.slope_ns_per_byte
        return tuple(
            (median - (a + b * size)) / median
            for size, median in zip(self.sizes, self.medians)
        )

    @property
    def ring_alpha_ns(self) -> float:
        return self.intercept_ns / (2 * (self.world_size - 1))

    @property
    def ring_link_gb_per_second(self) -> float | None:
        """The asymptotic busbw of the line; ``None`` for a slope <= 0."""

        if not self.slope_ns_per_byte > 0.0:
            return None
        return 2 * (self.world_size - 1) / (self.world_size * self.slope_ns_per_byte)

    @property
    def crossover_bytes(self) -> float | None:
        """The size where a = b * S; ``None`` unless both are positive."""

        if not (self.intercept_ns > 0.0 and self.slope_ns_per_byte > 0.0):
            return None
        return self.intercept_ns / self.slope_ns_per_byte

    def to_mapping(self) -> dict[str, object]:
        link = self.ring_link_gb_per_second
        return {
            "intercept_ns": self.intercept_ns,
            "slope_ns_per_byte": self.slope_ns_per_byte,
            "points": len(self.sizes),
            "max_relative_residual": self.max_relative_residual,
            "residuals": list(self.residuals),
            "crossover_bytes": self.crossover_bytes,
            "asymptotic_algbw_gb_per_second": (
                1.0 / self.slope_ns_per_byte if link is not None else None
            ),
            "ring_alpha_ns": self.ring_alpha_ns,
            "ring_link_gb_per_second": link,
        }


def world_fit(
    world_size: int, sizes: Sequence[int], medians: Sequence[int]
) -> WorldFit:
    """Fit the declared model to the medians of one world."""

    _require(
        type(world_size) is int and world_size >= 2,
        "world_size must be an integer of at least 2",
    )
    try:
        line = fit_line(tuple(sizes), tuple(medians))
    except GpuTimingError as error:
        raise GlooAllreduceError(str(error)) from error
    return WorldFit(
        world_size=world_size,
        sizes=tuple(sizes),
        medians=tuple(medians),
        intercept_ns=line.intercept_ns,
        slope_ns_per_byte=line.slope_ns_per_flop,
        max_relative_residual=line.max_relative_residual,
    )


def predicted_ns(world_size: int, nbytes: int, alpha_ns: float, link: float) -> float:
    """The ring time of one size from one alpha and one link bandwidth."""

    return 2 * (world_size - 1) * alpha_ns + 2 * (world_size - 1) * nbytes / (
        world_size * link
    )


def ring_comparison(
    fits: Mapping[int, WorldFit], reference: int, tolerance: float
) -> dict[str, object]:
    """Predict every world from the ring pair of the reference world."""

    _require(reference in fits, "the reference world has no fit")
    _require(
        type(tolerance) is float and 0.0 < tolerance <= 1.0,
        "tolerance must be in (0, 1]",
    )
    base = fits[reference]
    alpha, link = base.ring_alpha_ns, base.ring_link_gb_per_second
    worlds = []
    for world_size, fit in sorted(fits.items()):
        row: dict[str, object] = {
            "world_size": world_size,
            "reference": world_size == reference,
            "ring_alpha_ns": fit.ring_alpha_ns,
            "ring_link_gb_per_second": fit.ring_link_gb_per_second,
            "alpha_ratio": (fit.ring_alpha_ns / alpha if alpha > 0.0 else None),
            "link_ratio": (
                fit.ring_link_gb_per_second / link
                if link is not None and fit.ring_link_gb_per_second is not None
                else None
            ),
        }
        if link is None:
            row.update(predicted_ns=None, errors=None, max_abs_error=None, agrees=None)
        else:
            predictions = [
                predicted_ns(world_size, size, alpha, link) for size in fit.sizes
            ]
            errors = [
                (predicted - median) / median
                for predicted, median in zip(predictions, fit.medians)
            ]
            worst = max(abs(error) for error in errors)
            row.update(
                predicted_ns=predictions,
                errors=errors,
                max_abs_error=worst,
                agrees=worst <= tolerance,
            )
        worlds.append(row)
    return {
        "formula": RING_FORMULA,
        "prediction_rule": PREDICTION_RULE,
        "reference_world_size": reference,
        "tolerance": tolerance,
        "worlds": worlds,
    }
