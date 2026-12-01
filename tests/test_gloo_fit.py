import pytest

from ai_journey.gloo_config import GlooAllreduceError
from ai_journey.gloo_fit import predicted_ns, ring_comparison, world_fit

SIZES = tuple(1024 * 4**k for k in range(9))


def ring_medians(world_size, alpha_ns, link):
    """Exact integer ring times: every size is a multiple of 16 bytes."""

    return tuple(
        int(
            2 * (world_size - 1) * alpha_ns
            + 2 * (world_size - 1) * size // (world_size * link)
        )
        for size in SIZES
    )


def test_an_exact_line_returns_its_intercept_slope_and_zero_residuals():
    medians = tuple(400_000 + size // 4 for size in SIZES)
    fit = world_fit(2, SIZES, medians)
    mapping = fit.to_mapping()

    assert fit.intercept_ns == pytest.approx(400_000, rel=1e-12)
    assert fit.slope_ns_per_byte == pytest.approx(0.25, rel=1e-12)
    assert max(abs(value) for value in fit.residuals) < 1e-12
    assert max(abs(value) for value in fit.residuals) == fit.max_relative_residual
    assert mapping["crossover_bytes"] == pytest.approx(1_600_000, rel=1e-12)
    assert mapping["asymptotic_algbw_gb_per_second"] == pytest.approx(4.0, rel=1e-12)
    # With n = 2 the ring alpha is a / 2 and the link is the asymptotic busbw.
    assert mapping["ring_alpha_ns"] == pytest.approx(200_000, rel=1e-12)
    assert mapping["ring_link_gb_per_second"] == pytest.approx(4.0, rel=1e-12)
    assert mapping["points"] == 9


def test_worlds_that_follow_one_ring_pair_agree_with_the_reference():
    fits = {n: world_fit(n, SIZES, ring_medians(n, 100_000, 4)) for n in (2, 4, 8)}
    comparison = ring_comparison(fits, 2, 0.25)

    assert comparison["reference_world_size"] == 2
    for row in comparison["worlds"]:
        assert row["alpha_ratio"] == pytest.approx(1.0, rel=1e-9)
        assert row["link_ratio"] == pytest.approx(1.0, rel=1e-9)
        assert row["max_abs_error"] < 1e-9
        assert row["agrees"] is True
    assert [row["reference"] for row in comparison["worlds"]] == [True, False, False]


def test_a_world_with_a_slower_link_departs_from_the_ring_formula():
    fits = {
        2: world_fit(2, SIZES, ring_medians(2, 100_000, 4)),
        8: world_fit(8, SIZES, ring_medians(8, 100_000, 1)),
    }
    row = ring_comparison(fits, 2, 0.25)["worlds"][1]

    assert row["link_ratio"] == pytest.approx(0.25, rel=1e-9)
    assert row["alpha_ratio"] == pytest.approx(1.0, rel=1e-9)
    # At 64 MiB the size part dominates: the prediction is about a quarter.
    assert row["errors"][-1] == pytest.approx(-0.74, abs=0.01)
    assert row["agrees"] is False
    assert row["predicted_ns"][0] == predicted_ns(
        8, SIZES[0], fits[2].ring_alpha_ns, fits[2].ring_link_gb_per_second
    )


def test_a_falling_line_has_no_link_and_predicts_nothing():
    medians = tuple(10_000_000 - size // 16 for size in SIZES)
    fit = world_fit(4, SIZES, medians)
    mapping = fit.to_mapping()
    row = ring_comparison({4: fit}, 4, 0.5)["worlds"][0]

    assert fit.slope_ns_per_byte < 0
    assert mapping["ring_link_gb_per_second"] is None
    assert mapping["asymptotic_algbw_gb_per_second"] is None
    assert mapping["crossover_bytes"] is None
    assert row["predicted_ns"] is None and row["agrees"] is None


def test_a_fit_needs_three_points_and_a_declared_reference():
    with pytest.raises(GlooAllreduceError, match="at least 3"):
        world_fit(2, SIZES[:2], (1, 2))
    fits = {2: world_fit(2, SIZES, ring_medians(2, 100_000, 4))}
    with pytest.raises(GlooAllreduceError, match="reference world"):
        ring_comparison(fits, 4, 0.25)
    with pytest.raises(GlooAllreduceError, match="tolerance"):
        ring_comparison(fits, 2, 0)
