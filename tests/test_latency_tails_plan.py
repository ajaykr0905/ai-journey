"""The plan table and the closed form of the interval count."""

import pytest

from ai_journey.latency_tails_interval import min_samples_for_interval, rank_interval
from ai_journey.latency_tails_plan import plan_rows


@pytest.mark.parametrize("p", ("50", "75", "90", "95", "99"))
@pytest.mark.parametrize("level", ("0.8", "0.9", "0.95", "0.99"))
def test_the_closed_form_matches_the_binomial_table(p, level):
    count = min_samples_for_interval(p, level)

    assert rank_interval(count, p, level).available
    assert count == 1 or not rank_interval(count - 1, p, level).available


def test_the_plan_of_the_pinned_grid():
    rows = plan_rows(("90", "95", "99", "99.9"), ("0.9", "0.95", "0.99"), 8)
    table = {(row["percentile"], row["level"]): row for row in rows}

    assert len(rows) == 12
    assert [
        table["99", level]["with_interval"] for level in ("0.9", "0.95", "0.99")
    ] == [299, 368, 528]
    assert table["99.9", "0.95"]["with_interval"] == 3688
    assert table["99.9", "0.99"]["with_interval"] == 5296
    assert table["99", "0.95"]["below_maximum"] == 100
    assert table["99", "0.95"]["passes"] == 46
    assert table["95", "0.95"]["with_interval"] == 72
    assert all(row["below_maximum"] <= row["with_interval"] for row in rows)
