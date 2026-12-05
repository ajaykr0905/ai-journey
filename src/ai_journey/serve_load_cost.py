"""Price a million output tokens from a declared hourly price.

The cost of one million output tokens is the hourly price over the tokens
of one hour, in millions:

    usd_per_million = usd_per_hour / (tokens_per_hour / 10**6)
    tokens_per_hour = output_tokens * 3600 * 10**9 / wall_ns

The code multiplies exact fractions and rounds once, so a verifier with
its own code gets the same bits:
``usd_per_hour * wall_ns * 10**6 / (output_tokens * 3600 * 10**9)``.

The price is a declared input: the retail price of an Azure instance that
the config names. The tokens and the wall time are a measurement of the
host that ran the test. This host is not that instance, so a row shows
the arithmetic of the formula with the throughput of this host. It does
not state the cost per token on the instance. Nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

from .serve_load_config import ServeLoadConfig, ServeLoadError

NS_PER_HOUR = 3600 * 10**9
TOKENS_PER_MILLION = 10**6
COST_RULE = (
    "usd_per_million_output_tokens = usd_per_hour * wall_ns * 10**6 / "
    "(output_tokens * 3600 * 10**9) with the median wall_ns of the side, as "
    "exact fractions rounded once to a float; the range uses the p25 (faster) "
    "and the p75 (slower) wall_ns"
)
COST_BOUNDARY = (
    "Each usd_per_hour is a declared Azure retail price, and each throughput is "
    "a measurement of the host that made this report. This host is not that "
    "instance. A row shows the arithmetic of the cost formula with the "
    "throughput of this host, not the cost per token on the instance."
)


def _positive(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ServeLoadError(f"{name} must be a positive integer")
    return value


def tokens_per_hour(output_tokens: int, wall_ns: int) -> float:
    """Output tokens that one hour holds at the rate of one pass."""

    tokens = _positive(output_tokens, "output_tokens")
    return tokens * NS_PER_HOUR / _positive(wall_ns, "wall_ns")


def usd_per_million(usd_per_hour: Fraction, output_tokens: int, wall_ns: int) -> float:
    """USD of one million output tokens, rounded once from exact fractions."""

    if type(usd_per_hour) is not Fraction or usd_per_hour <= 0:
        raise ServeLoadError("usd_per_hour must be a positive Fraction")
    tokens = _positive(output_tokens, "output_tokens")
    wall = _positive(wall_ns, "wall_ns")
    return float(usd_per_hour * wall * TOKENS_PER_MILLION / (tokens * NS_PER_HOUR))


def cost_rows(
    config: ServeLoadConfig, sides: Sequence[dict[str, object]]
) -> list[dict[str, object]]:
    """One row for each declared price and each measured side, in that order.

    Each side needs its ``side``, ``device``, ``batch_size``,
    ``output_tokens`` and ``wall`` summary.
    """

    if not isinstance(config, ServeLoadConfig):
        raise TypeError("config must be a ServeLoadConfig")
    rows = []
    for price in config.prices:
        for side in sides:
            tokens, wall = side["output_tokens"], side["wall"]
            rows.append(
                {
                    "price": price.key,
                    "side": side["side"],
                    "device": side["device"],
                    "batch_size": side["batch_size"],
                    "usd_per_hour": price.usd_per_hour.value,
                    "output_tokens_per_hour": tokens_per_hour(
                        tokens, wall["median_ns"]
                    ),
                    "usd_per_million_output_tokens": usd_per_million(
                        price.hourly, tokens, wall["median_ns"]
                    ),
                    "usd_per_million_output_tokens_range": [
                        usd_per_million(price.hourly, tokens, wall["p25_ns"]),
                        usd_per_million(price.hourly, tokens, wall["p75_ns"]),
                    ],
                }
            )
    return rows
