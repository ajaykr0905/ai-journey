"""One rank of a Day 83 gloo world: time the sweep and write the samples.

The launcher starts this module once for each rank. The rank joins the
world through a ``FileStore`` on the file that the plan names, with the
gloo backend and the declared collective timeout, then runs each message
size of the sweep as nccl-tests ``all_reduce_perf`` does, with these
differences:

- each iteration copies the rank's input into the work tensor first, so
  every all-reduce sums the same inputs and every result can be checked;
- ``dist.barrier()`` runs before each iteration, untimed, and the clock
  covers only ``dist.all_reduce``, so each iteration is timed alone and the
  report can take the maximum over the ranks for each iteration;
- after the clock stops, the rank compares the result with the exact
  expected sum, for the warmup iterations and the timed iterations.

Only ``time.perf_counter_ns`` times the real run. The result file holds the
raw samples, the check counts and the SHA-256 of the last result of each
size. It names no host, user or path.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

from .gloo_config import BACKEND, ELEMENT_BYTES, INTERFACE_VARIABLE
from .gloo_launch import RESULT_SCHEMA, read_plan, write_json

TIMER = "time.perf_counter_ns"
# Elements per step of a mismatch count, so its mask holds at most 256 KiB.
CHECK_CHUNK = 1 << 18


class TorchGloo:
    """The real collectives of the default process group."""

    def __init__(self) -> None:
        import torch.distributed as dist

        self._dist = dist

    def barrier(self) -> None:
        self._dist.barrier()

    def all_reduce(self, tensor: object) -> None:
        self._dist.all_reduce(tensor, op=self._dist.ReduceOp.SUM)


def run_sweep(
    collective: object,
    *,
    rank: int,
    world_size: int,
    sizes: Sequence[int],
    warmup: int,
    iterations: int,
    period: int,
    clock: Callable[[], int] = time.perf_counter_ns,
) -> list[dict[str, object]]:
    """Time each size and check every result; return one record per size.

    For a message of S bytes, a rank holds three tensors of S bytes: its
    input, its work tensor and the exact sum, as ``BUFFERS_PER_RANK`` of the
    config counts. The pattern is int32, the products scale float32 copies
    in place, the digest reads the work tensor in place, and a mismatch count
    compares ``CHECK_CHUNK`` elements at a time. Thus no step holds a fourth
    tensor of S bytes. Gloo adds its own scratch space inside each call.
    """

    import torch

    total = world_size * (world_size + 1) // 2
    records = []
    for nbytes in sizes:
        elements = nbytes // ELEMENT_BYTES
        pattern = torch.arange(elements, dtype=torch.int32).remainder_(period).add_(1)
        # The config keeps each product below 2^24, so float32 holds it exactly.
        source = pattern.to(torch.float32).mul_(rank + 1)
        expected = pattern.to(torch.float32).mul_(total)
        del pattern
        work = torch.empty_like(source)
        samples: list[int] = []
        mismatched_results = 0
        mismatched_elements = 0
        for index in range(warmup + iterations):
            work.copy_(source)
            collective.barrier()
            started = clock()
            collective.all_reduce(work)
            elapsed = clock() - started
            if index >= warmup:
                samples.append(elapsed)
            if not torch.equal(work, expected):
                mismatched_results += 1
                mismatched_elements += _mismatched_elements(work, expected)
        # On a little-endian host this is a view of the work tensor, not a copy.
        output = work.numpy().astype("<f4", copy=False)
        records.append(
            {
                "bytes": nbytes,
                "elements": elements,
                "samples_ns": samples,
                "checked_results": warmup + iterations,
                "mismatched_results": mismatched_results,
                "mismatched_elements": mismatched_elements,
                "output_sha256": sha256(output).hexdigest(),
            }
        )
        del source, expected, work, output
    return records


def _mismatched_elements(work: object, expected: object) -> int:
    """Count the elements that differ, one block of ``CHECK_CHUNK`` at a time."""

    import torch

    count = 0
    for start in range(0, work.numel(), CHECK_CHUNK):
        stop = start + CHECK_CHUNK
        count += int(torch.count_nonzero(work[start:stop] != expected[start:stop]))
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai_journey.gloo_worker",
        description="One rank of a Day 83 gloo all-reduce world.",
        allow_abbrev=False,
    )
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--result", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Join the world, run the sweep, leave the world, then write the result."""

    args = build_parser().parse_args(argv)
    plan, rendezvous = read_plan(args.plan)
    if not 0 <= args.rank < plan.world_size:
        raise SystemExit(f"rank must be in [0, {plan.world_size})")
    import torch
    import torch.distributed as dist

    torch.set_num_threads(plan.threads_per_rank)
    timeout = timedelta(seconds=plan.collective_timeout_seconds)
    started = time.perf_counter_ns()
    # torch does not decode the path of a file:// URL, so an encoded space
    # would name another file; the store takes the path as it is.
    store = dist.FileStore(rendezvous, plan.world_size)
    store.set_timeout(timeout)
    dist.init_process_group(
        BACKEND,
        store=store,
        rank=args.rank,
        world_size=plan.world_size,
        timeout=timeout,
    )
    init_ns = time.perf_counter_ns() - started
    try:
        backend = str(dist.get_backend())
        sizes = run_sweep(
            TorchGloo(),
            rank=args.rank,
            world_size=plan.world_size,
            sizes=plan.sizes_bytes,
            warmup=plan.warmup,
            iterations=plan.iterations,
            period=plan.input_period,
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()
    write_json(
        args.result,
        {
            "schema": RESULT_SCHEMA,
            "rank": args.rank,
            "world_size": plan.world_size,
            "backend": backend,
            "timer": TIMER,
            "torch_version": str(torch.__version__),
            "torch_threads": torch.get_num_threads(),
            "interface": os.environ.get(INTERFACE_VARIABLE),
            "init_ns": init_ns,
            "sizes": sizes,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
