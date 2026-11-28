"""Owned subprocess ranks for the Day 84 gloo workers, under one deadline.

The earlier lab's ``ddp_launch.launch_training`` starts only its training
worker and leases checkpoint paths, so this lab keeps its own small
supervisor and reuses that lab's failure types. Each rank runs
``python -m <module>`` with one torch thread, meets the others through a
``file://`` rendezvous in a private temporary folder, and writes one JSON
file there. A rank that fails or a deadline that passes stops every rank.
A failure names one failed rank and carries the tail of its log; a timeout
names the deadline and carries no log. Nothing outside the temporary folder
is written.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from .ddp_bucket_sim import DdpBucketError
from .ddp_launch import WorkerFailure, WorkerTimeout
from .memory_access_report_io import read_json_object

MODULE_PREFIX = "ai_journey.ddp_bucket_"
MAX_RANK_OUTPUT_BYTES = 16 * 1024 * 1024
LOG_TAIL_BYTES = 2000
POLL_SECONDS = 0.02


def _tail(path: Path) -> str:
    try:
        payload = path.read_bytes()[-LOG_TAIL_BYTES:]
    except OSError:
        return ""
    return payload.decode("utf-8", errors="replace")


def launch_ranks(
    module: str,
    arguments: Sequence[str],
    *,
    world_size: int,
    timeout_seconds: int,
) -> list[dict]:
    """Run ``world_size`` ranks of one lab worker; return each rank's JSON.

    Raises ``WorkerFailure`` when a rank exits nonzero and ``WorkerTimeout``
    when the deadline passes; every rank is reaped before either is raised.
    """

    if type(module) is not str or not module.startswith(MODULE_PREFIX):
        raise DdpBucketError(f"worker module must start with {MODULE_PREFIX}")
    if any(type(item) is not str for item in arguments):
        raise DdpBucketError("worker arguments must be strings")
    if type(world_size) is not int or not 1 <= world_size <= 4:
        raise DdpBucketError("world_size must be an integer in [1, 4]")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 900:
        raise DdpBucketError("timeout_seconds must be an integer in [1, 900]")
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="ai-journey-ddp-bucket-") as temporary:
        folder = Path(temporary)
        rendezvous = (folder / "rendezvous").as_uri()
        processes: list[subprocess.Popen] = []
        logs = []
        try:
            for rank in range(world_size):
                log = open(folder / f"rank-{rank}.log", "wb")
                logs.append(log)
                command = [
                    sys.executable,
                    "-m",
                    module,
                    *arguments,
                    "--rank",
                    str(rank),
                    "--world-size",
                    str(world_size),
                    "--rendezvous",
                    rendezvous,
                    "--output",
                    str(folder / f"rank-{rank}.json"),
                ]
                processes.append(
                    subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        env=environment,
                    )
                )
            deadline = time.monotonic() + timeout_seconds
            while True:
                statuses = [process.poll() for process in processes]
                failed = [
                    rank
                    for rank, status in enumerate(statuses)
                    if status not in (None, 0)
                ]
                if failed:
                    raise WorkerFailure(
                        f"rank {failed[0]} of {module} exited with status "
                        f"{statuses[failed[0]]}: "
                        + _tail(folder / f"rank-{failed[0]}.log")
                    )
                if all(status == 0 for status in statuses):
                    break
                if time.monotonic() >= deadline:
                    raise WorkerTimeout(
                        f"{module} passed its {timeout_seconds} second deadline"
                    )
                time.sleep(POLL_SECONDS)
            return [
                read_json_object(
                    folder / f"rank-{rank}.json",
                    max_bytes=MAX_RANK_OUTPUT_BYTES,
                    label="rank output",
                )
                for rank in range(world_size)
            ]
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for log in logs:
                log.close()
