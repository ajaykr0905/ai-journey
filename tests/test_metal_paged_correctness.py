import numpy
import pytest

from ai_journey.metal_paged_config import PagedCase
from ai_journey.metal_paged_correctness import (
    RULES,
    cache_sentinel_rows,
    check_case,
    check_probe,
    pool_sentinel_rows,
)
from ai_journey.metal_paged_plan import KERNEL_SIDES
from ai_journey.metal_paged_reference import DecodeLayout, place_blocks
from ai_journey.metal_paged_source import MetalPagedError
from test_metal_paged_emulator import PagedEmulator

CASE = PagedCase((1, 7, 33, 300), 64, "wide_scores", 3)


def test_a_case_runs_every_kernel_side_and_records_its_sentinels():
    record = check_case(PagedEmulator(), seed=86, index=0, case=CASE, repeats=2)
    mapping = record.to_mapping()

    assert set(mapping["outputs"]) == set(KERNEL_SIDES)
    for side, entry in mapping["outputs"].items():
        assert entry["identical_repeats"] is True
        assert 0 <= entry["max_bound_ratio"] <= 1
        assert entry["launch"]["groups"] == [32]
    assert set(mapping["placements"]) == {"8", "16", "32"}
    pool = mapping["placements"]["16"]
    assert (pool["used_blocks"], pool["free_blocks"]) == (1 + 1 + 3 + 19, 3)
    assert pool["sentinel_rows"] == 8 * (27 * 16 - 341)
    assert mapping["contiguous"] == {
        "stride": 303,
        "sentinel_rows": 8 * (4 * 303 - 341),
    }
    assert mapping["layout"]["tokens"] == 341
    assert len(mapping["reference_sha256"]) == 64
    assert "finite" in RULES


def test_the_sentinel_rows_count_free_blocks_tail_slots_and_pads():
    layout = DecodeLayout((3, 9), 64)
    placement = place_blocks(86, 0, 0, layout, 8, 2)

    assert pool_sentinel_rows(layout, placement) == 8 * (5 * 8 - 12)
    assert cache_sentinel_rows(layout, 12) == 8 * (24 - 12)


def _broken(where):
    def corrupt(side, output):
        output = output.copy()
        if side == "p1_b16":
            if where == "guard":
                output[-1] = numpy.float32(0.0)
            elif where == "nan":
                output[3] = numpy.float32("nan")
            else:
                output[3] = numpy.float32(output[3] + 0.25)
        return output

    return corrupt


@pytest.mark.parametrize(
    ("where", "match"),
    [("guard", "guard row"), ("nan", "not finite"), ("value", "exceeds its bound")],
)
def test_a_side_that_breaks_a_rule_stops_the_run(where, match):
    with pytest.raises(MetalPagedError, match=match):
        check_case(
            PagedEmulator(corrupt=_broken(where)),
            seed=86,
            index=0,
            case=CASE,
            repeats=2,
        )


def test_a_repeat_that_differs_is_measured_not_refused():
    calls = {"count": 0}

    def wobble(side, output):
        calls["count"] += 1
        if side == "c1" and calls["count"] % 2 == 0:
            output = output.copy()
            output[0] = numpy.nextafter(output[0], numpy.float32(2.0))
        return output

    record = check_case(
        PagedEmulator(corrupt=wobble), seed=86, index=0, case=CASE, repeats=2
    )
    assert record.outputs["c1"]["identical_repeats"] is False
    assert record.outputs["p1_b8"]["identical_repeats"] is True


def test_a_probe_that_breaks_the_assumption_stops_the_run():
    class BadProbe(PagedEmulator):
        def exp_probe(self, arguments):
            return super().exp_probe(arguments) * numpy.float32(1.001)

    assert check_probe(PagedEmulator())["holds"] is True
    with pytest.raises(MetalPagedError, match="exp probe"):
        check_probe(BadProbe())
