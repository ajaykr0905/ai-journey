from hashlib import sha256

import numpy
import pytest

from ai_journey import gloo_worker
from ai_journey.gloo_config import expected_sha256
from ai_journey.gloo_worker import run_sweep

torch = pytest.importorskip("torch")


class ExactSum:
    """A stand-in collective that writes the exact sum, as a correct gloo does."""

    def __init__(self, world_size, period):
        self.total = world_size * (world_size + 1) // 2
        self.period = period
        self.calls = []

    def barrier(self):
        self.calls.append("barrier")

    def all_reduce(self, tensor):
        self.calls.append("all_reduce")
        index = torch.arange(tensor.numel(), dtype=torch.int64)
        tensor.copy_(((index % self.period + 1) * self.total).to(torch.float32))


class NoOp(ExactSum):
    """A stand-in collective that leaves the input in place: every check fails."""

    def all_reduce(self, tensor):
        self.calls.append("all_reduce")


class Clock:
    """Reads 0, 7, 14, ...: each timed call lasts 7 ns."""

    def __init__(self):
        self.now = 0

    def __call__(self):
        value = self.now
        self.now += 7
        return value


def test_each_size_times_only_the_iterations_after_the_warmup():
    collective = ExactSum(4, 251)
    records = run_sweep(
        collective,
        rank=2,
        world_size=4,
        sizes=(1024, 65536),
        warmup=2,
        iterations=3,
        period=251,
        clock=Clock(),
    )

    assert collective.calls == ["barrier", "all_reduce"] * 10
    for record, nbytes in zip(records, (1024, 65536)):
        assert record["bytes"] == nbytes and record["elements"] == nbytes // 4
        assert record["samples_ns"] == [7, 7, 7]
        assert record["checked_results"] == 5
        assert record["mismatched_results"] == record["mismatched_elements"] == 0
        assert record["output_sha256"] == expected_sha256(4, nbytes // 4, 251)


def test_a_collective_that_does_not_sum_fails_every_check():
    records = run_sweep(
        NoOp(2, 7),
        rank=0,
        world_size=2,
        sizes=(64,),
        warmup=1,
        iterations=3,
        period=7,
        clock=Clock(),
    )

    (record,) = records
    # Rank 0 holds 1 * pattern and the sum is 3 * pattern: all 16 values differ.
    assert record["mismatched_results"] == 4
    assert record["mismatched_elements"] == 4 * 16
    pattern = [(index % 7 + 1) for index in range(16)]
    own = torch.tensor(pattern, dtype=torch.float32).numpy().astype("<f4")
    assert record["output_sha256"] == sha256(own.tobytes()).hexdigest()


def test_the_mismatch_count_reads_every_block_of_the_result(monkeypatch):
    monkeypatch.setattr(gloo_worker, "CHECK_CHUNK", 5)

    (record,) = run_sweep(
        NoOp(2, 7),
        rank=1,
        world_size=2,
        sizes=(64,),
        warmup=0,
        iterations=2,
        period=7,
        clock=Clock(),
    )

    # Rank 1 holds 2 * pattern and the sum is 3 * pattern. The 16 values are
    # counted in blocks of 5, 5, 5 and 1, and every value differs.
    assert record["mismatched_results"] == 2
    assert record["mismatched_elements"] == 2 * 16
    own = (2 * (numpy.arange(16) % 7 + 1)).astype("<f4")
    assert record["output_sha256"] == sha256(own.tobytes()).hexdigest()
