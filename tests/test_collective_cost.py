"""Tests that the alpha-beta closed forms equal the simulator's own counts."""

from fractions import Fraction

import pytest

from ai_journey.collective_cost import (
    ALGORITHMS,
    AlphaBeta,
    bandwidth_coefficient,
    cost_counts,
    crossover,
    fanout_sum,
    latency_steps,
    lower_bound_bytes,
)
from ai_journey.collective_double_tree import double_tree_schedule
from ai_journey.collective_ring import ring_schedule
from ai_journey.collective_schedule import (
    CollectiveError,
    Schedule,
    Step,
    Transfer,
    check_allreduce,
    partition,
)
from ai_journey.collective_tree import nccl_btree, tree_schedule

RANKS = range(2, 17)
BUILDERS = {
    "ring": ring_schedule,
    "tree": tree_schedule,
    "double_tree": double_tree_schedule,
}
MODEL = AlphaBeta.from_link(Fraction(1), Fraction(100))


@pytest.mark.parametrize("ranks", RANKS)
def test_the_closed_forms_equal_the_simulator_counts(ranks):
    for elements in [*range(1, 34), 97, 255, 1000]:
        for algorithm, build in BUILDERS.items():
            counts = build(ranks, elements).counts()
            formula = cost_counts(algorithm, ranks, elements)

            assert (formula.steps, formula.critical_bytes) == (
                counts.steps,
                counts.critical_bytes,
            ), (algorithm, ranks, elements)


@pytest.mark.parametrize("ranks", (32, 64))
def test_the_closed_forms_hold_for_the_ranks_of_four_and_eight_nodes(ranks):
    # The topology table prices these rank counts with the closed forms.
    for elements in (1, ranks - 1, 2 * ranks, 2 * ranks + 3, 1000):
        for algorithm, build in BUILDERS.items():
            counts = build(ranks, elements).counts()
            formula = cost_counts(algorithm, ranks, elements)

            assert (formula.steps, formula.critical_bytes) == (
                counts.steps,
                counts.critical_bytes,
            ), (algorithm, ranks, elements)


def test_the_simulator_refuses_the_128_ranks_of_sixteen_nodes():
    for build in BUILDERS.values():
        with pytest.raises(CollectiveError, match="ranks"):
            build(128, 1024)
    assert cost_counts("double_tree", 128, 1024).steps == 14


@pytest.mark.parametrize("element_bytes", (1, 2, 8))
def test_the_forms_scale_with_the_element_width(element_bytes):
    for ranks, elements in ((3, 10), (8, 61), (13, 5)):
        for algorithm, build in BUILDERS.items():
            counts = build(ranks, elements, element_bytes).counts()
            formula = cost_counts(algorithm, ranks, elements, element_bytes)
            assert formula.critical_bytes == counts.critical_bytes


def test_the_fanout_sum_is_the_tree_level_fanout():
    for ranks in range(2, 65):
        assert fanout_sum(ranks) == sum(nccl_btree(ranks).level_fanout), ranks
    assert [fanout_sum(n) for n in (2, 3, 4, 5, 8, 9, 16, 17)] == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
    ]


@pytest.mark.parametrize("ranks", RANKS)
def test_the_ring_reaches_the_nccl_tests_bound_and_no_schedule_beats_it(ranks):
    for elements in (ranks, 3 * ranks, 2 * ranks + 3, 97):
        bound = lower_bound_bytes(ranks, elements, 4)
        for algorithm, build in BUILDERS.items():
            assert build(ranks, elements).counts().critical_bytes >= bound
        if elements % ranks == 0:
            assert ring_schedule(ranks, elements).counts().critical_bytes == bound


@pytest.mark.parametrize("ranks", RANKS)
def test_the_coefficients_are_the_simulated_bytes_per_message_byte(ranks):
    elements = 2 * ranks * 3
    for algorithm, build in BUILDERS.items():
        schedule = build(ranks, elements)
        ratio = Fraction(schedule.counts().critical_bytes, schedule.message_bytes)
        assert bandwidth_coefficient(algorithm, ranks) == ratio
    assert bandwidth_coefficient("ring", ranks) < 2
    assert bandwidth_coefficient("ring", ranks) <= bandwidth_coefficient(
        "double_tree", ranks
    )


def direct_schedule(ranks, elements):
    """Every rank adds its whole buffer into every other rank in one step."""

    chunks = partition(elements, 1)
    whole = chunks[0]
    transfers = tuple(
        Transfer(source, destination, 0, whole.start, whole.stop, "reduce")
        for source in range(ranks)
        for destination in range(ranks)
        if source != destination
    )
    return Schedule("direct", ranks, elements, 4, chunks, (Step("direct", transfers),))


@pytest.mark.parametrize("ranks", RANKS)
def test_a_direct_schedule_takes_one_step_so_no_tree_is_latency_optimal(ranks):
    # A step may carry several messages per rank, so one step is enough.
    elements = 2 * ranks + 3
    schedule = direct_schedule(ranks, elements)
    counts = schedule.counts()

    assert check_allreduce(schedule, seed=83).passed
    assert counts.steps == 1 < latency_steps("tree", ranks)
    assert counts.critical_bytes == (ranks - 1) * elements * 4


def test_the_trees_take_fewer_steps_from_four_ranks_on():
    for ranks in range(2, 129):
        ring = latency_steps("ring", ranks)
        for tree in ("tree", "double_tree"):
            steps = latency_steps(tree, ranks)
            assert steps <= ring
            assert (steps < ring) == (ranks >= 4)
    assert [latency_steps("double_tree", n) for n in (8, 16, 64, 128)] == [
        6,
        8,
        12,
        14,
    ]
    assert [latency_steps("ring", n) for n in (8, 16, 64, 128)] == [14, 30, 126, 254]


@pytest.mark.parametrize("ranks", range(4, 17))
def test_a_tree_wins_below_the_crossover_and_the_ring_above_it(ranks):
    for tree in ("tree", "double_tree"):
        point = crossover(ranks, MODEL, tree)
        assert point.kind == "crossover"
        unit = 2 * ranks
        below = int(point.message_bytes / 4) // unit * unit
        above = below + unit
        if below:
            low_tree = cost_counts(tree, ranks, below).seconds(MODEL)
            low_ring = cost_counts("ring", ranks, below).seconds(MODEL)
            assert low_tree <= low_ring
        high_tree = cost_counts(tree, ranks, above).seconds(MODEL)
        high_ring = cost_counts("ring", ranks, above).seconds(MODEL)
        assert high_ring < high_tree
        # At the crossover itself, the two smooth times are equal.
        at = point.message_bytes
        assert (
            latency_steps(tree, ranks) * MODEL.alpha_seconds
            + bandwidth_coefficient(tree, ranks) * at * MODEL.beta_seconds_per_byte
            == latency_steps("ring", ranks) * MODEL.alpha_seconds
            + bandwidth_coefficient("ring", ranks) * at * MODEL.beta_seconds_per_byte
        )


def test_small_rank_counts_have_no_crossover():
    assert crossover(2, MODEL).kind == "equal"
    assert crossover(2, MODEL, "tree").kind == "ring_never_slower"
    assert crossover(3, MODEL).kind == "ring_never_slower"
    assert crossover(2, MODEL).message_bytes is None
    # The double tree crossover for 8 ranks: 8 alpha over (5 - 7/4) beta.
    assert crossover(8, MODEL).message_bytes == Fraction(8 * 10**5 * 4, 13)


def test_the_model_refuses_bad_inputs():
    with pytest.raises(CollectiveError, match="positive Fraction"):
        AlphaBeta(1e-6, Fraction(1, 10**11))
    with pytest.raises(CollectiveError, match="positive Fraction"):
        AlphaBeta.from_link(Fraction(0), Fraction(100))
    with pytest.raises(CollectiveError, match="algorithm"):
        cost_counts("butterfly", 4, 8)
    with pytest.raises(CollectiveError, match="ranks"):
        latency_steps("ring", 1)
    with pytest.raises(TypeError):
        cost_counts("ring", 4, 8).seconds((1, 2))
    assert set(ALGORITHMS) == set(BUILDERS)
