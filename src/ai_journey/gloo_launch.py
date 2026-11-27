"""Start one gloo world of local worker processes and stop it cleanly.

A world is ``world_size`` processes of ``python -m ai_journey.gloo_worker``
on this host. The ranks meet through a file store in the private folder of
the world, as ``ai_journey.ddp_launch`` does, so the plan names no address
and no port. A TCP store on rank 0 listened on every interface of the
host, not on 127.0.0.1 alone, and the port that a probe reported free could
go to another process before rank 0 bound it. The gloo sockets bind the
address of the interface that ``GLOO_SOCKET_IFNAME`` names. Each worker
gets the settings that this host needs:

- ``GLOO_SOCKET_IFNAME`` names the loopback interface from
  ``socket.if_nameindex()``, ``lo0`` or ``lo``. Without it, gloo on the
  development host warned "Unable to resolve hostname to a (local)
  address" and fell back to the loopback address. The wrong name fails:
  ``lo`` on macOS stops in ``gloo/transport/uv/device.cc``.
- ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` hold the declared threads per
  rank, so eight ranks do not each start a full thread pool.
- ``GLOO_DEVICE_TRANSPORT`` and ``TORCH_GLOO_LAZY_INIT`` are removed, so the
  platform default transport and the full connection mesh apply. On the
  development host the default is libuv: ``TCP`` there fails with
  "unsupported gloo device".
- A caller value of a variable in ``REFUSED_VARIABLES`` stops the launch.
  Torch 2.15 reads each one in every rank to change what a collective runs,
  and the report records none of them. On the development host,
  ``TORCH_DISTRIBUTED_DEBUG=DETAIL`` made each 2-rank 1 KiB median 1.9 to
  3.4 times the median without it, with the same recorded settings and
  empty rank logs.

The launcher writes the plan into a private folder, starts every rank in
that folder, and polls. A rank that exits with an error stops the others at
once, because they would wait in a collective until its timeout. A world
that passes its deadline, or a SIGTERM or SIGINT to the launcher, stops
every rank: SIGTERM first, SIGKILL after the grace period, and a wait for
each process. The folder is removed after each of these stops and after a
normal end. A SIGKILL ends the launcher at once, so nothing stops the ranks
or removes the folder: the ranks run to the end of their sweep and write
their results into the folder. Only a world whose ranks all exit 0 returns,
with the result file of each rank.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .gloo_config import (
    ELEMENT_BYTES,
    INTERFACE_VARIABLE,
    MAX_ITERATIONS,
    MAX_MESSAGE_BYTES,
    MAX_PERIOD,
    MAX_SIZES,
    MAX_WARMUP,
    MAX_WORLD_SIZE,
    MIN_ITERATIONS,
    MIN_WORLD_SIZE,
    GlooAllreduceError,
    GlooConfig,
)
from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded

WORKER_MODULE = "ai_journey.gloo_worker"
PLAN_SCHEMA = "ai-journey.gloo-allreduce-plan.v2"
RENDEZVOUS_NAME = "rendezvous"
RESULT_SCHEMA = "ai-journey.gloo-allreduce-rank.v1"
LOOPBACK_NAMES = ("lo0", "lo")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
REMOVED_VARIABLES = ("GLOO_DEVICE_TRANSPORT", "TORCH_GLOO_LAZY_INIT")
# Each name maps to the one value that keeps a collective as torch ships it,
# or to None when the launcher accepts no value. In torch 2.15, DETAIL wraps
# each collective in extra checks, TORCH_DIST_NAN_CHECK=1 adds a NaN check to
# each one, the two buffer sizes set the flight recorder of each call, and
# TorchComms can replace the gloo backend.
REFUSED_VARIABLES = {
    "TORCH_DISTRIBUTED_DEBUG": "OFF",
    "TORCH_DIST_NAN_CHECK": "0",
    "TORCH_DISTRIBUTED_USE_TORCHCOMMS": "0",
    "TORCH_FR_BUFFER_SIZE": None,
    "TORCH_NCCL_TRACE_BUFFER_SIZE": None,
}
MAX_PLAN_BYTES = 64 * 1024
MAX_RESULT_BYTES = 4 << 20
POLL_SECONDS = 0.01
LOG_TAIL_BYTES = 1500
_PLAN_FIELDS = {
    "schema",
    "world_size",
    "rendezvous",
    "threads_per_rank",
    "collective_timeout_seconds",
    "sizes_bytes",
    "warmup",
    "iterations",
    "input_period",
}


class GlooUnavailableError(GlooAllreduceError):
    """Raised when this host cannot run torch.distributed with gloo."""


class GlooLaunchError(GlooAllreduceError):
    """Raised when a rank fails, or the launcher stops a world."""


class GlooTimeoutError(GlooLaunchError):
    """Raised when a world passes its deadline."""


def require_gloo(importer: Callable[[str], object] = importlib.import_module) -> str:
    """Return the torch version when torch.distributed with gloo can run here.

    The CLI calls this before it touches the output, so a host without the
    backend exits 3 and writes nothing.
    """

    try:
        torch = importer("torch")
        dist = importer("torch.distributed")
    except ImportError as error:
        raise GlooUnavailableError("torch is not installed") from error
    if not dist.is_available():
        raise GlooUnavailableError("this torch build has no torch.distributed")
    if not dist.is_gloo_available():
        raise GlooUnavailableError("this torch build has no gloo backend")
    return str(torch.__version__)


def loopback_interface(
    names: Callable[[], Sequence[tuple[int, str]]] = socket.if_nameindex,
) -> str:
    """Name the loopback interface by what the host lists, not by its platform."""

    present = {name for _, name in names()}
    for candidate in LOOPBACK_NAMES:
        if candidate in present:
            return candidate
    raise GlooLaunchError(f"no loopback interface among {LOOPBACK_NAMES}")


def package_root() -> Path:
    """The folder that holds ``ai_journey``, for the PYTHONPATH of each rank."""

    return Path(__file__).resolve().parents[1]


def worker_environment(
    base: Mapping[str, str], *, interface: str, threads: int, root: Path
) -> dict[str, str]:
    """Copy the caller's environment with the gloo and thread settings applied.

    A caller variable that would change each timed collective stops the copy,
    because the report could not show that the clock timed more than gloo.
    """

    for name, neutral in REFUSED_VARIABLES.items():
        value = base.get(name)
        if value is not None and (neutral is None or value.upper() != neutral):
            raise GlooLaunchError(
                f"{name}={value} changes each timed collective, and the report "
                f"cannot record it: unset {name} to time gloo alone"
            )
    environment = {
        key: value for key, value in base.items() if key not in REMOVED_VARIABLES
    }
    environment[INTERFACE_VARIABLE] = interface
    for name in THREAD_VARIABLES:
        environment[name] = str(threads)
    environment["PYTHONUNBUFFERED"] = "1"
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        os.pathsep.join((str(root), existing)) if existing else str(root)
    )
    return environment


def gloo_settings(interface: str, threads: int) -> dict[str, object]:
    """The settings that the launcher applied to every rank, as a report keeps them."""

    return {
        "interface": interface,
        "variables": {
            INTERFACE_VARIABLE: interface,
            **{name: str(threads) for name in THREAD_VARIABLES},
        },
        "removed": list(REMOVED_VARIABLES),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GlooAllreduceError(message)


def _count(value: object, name: str, low: int, high: int) -> int:
    _require(
        type(value) is int and low <= value <= high,
        f"{name} must be an integer in [{low}, {high}]",
    )
    return value


@dataclass(frozen=True)
class WorldPlan:
    """What every rank of one world runs: the sweep and its limits."""

    world_size: int
    threads_per_rank: int
    collective_timeout_seconds: int
    sizes_bytes: tuple[int, ...]
    warmup: int
    iterations: int
    input_period: int

    def __post_init__(self) -> None:
        _count(self.world_size, "world_size", MIN_WORLD_SIZE, MAX_WORLD_SIZE)
        _count(self.threads_per_rank, "threads_per_rank", 1, 4)
        _count(self.collective_timeout_seconds, "collective_timeout_seconds", 1, 600)
        _require(
            type(self.sizes_bytes) is tuple
            and 1 <= len(self.sizes_bytes) <= MAX_SIZES
            and all(
                type(size) is int
                and ELEMENT_BYTES <= size <= MAX_MESSAGE_BYTES
                and size % ELEMENT_BYTES == 0
                for size in self.sizes_bytes
            )
            and list(self.sizes_bytes) == sorted(set(self.sizes_bytes)),
            "sizes_bytes must be increasing multiples of 4 bytes",
        )
        _count(self.warmup, "warmup", 0, MAX_WARMUP)
        _count(self.iterations, "iterations", MIN_ITERATIONS, MAX_ITERATIONS)
        _count(self.input_period, "input_period", 2, MAX_PERIOD)

    def to_mapping(self, rendezvous: str) -> dict[str, object]:
        """The plan file of one launch: the plan and its rendezvous file."""

        return {
            "schema": PLAN_SCHEMA,
            "world_size": self.world_size,
            "rendezvous": _rendezvous(rendezvous),
            "threads_per_rank": self.threads_per_rank,
            "collective_timeout_seconds": self.collective_timeout_seconds,
            "sizes_bytes": list(self.sizes_bytes),
            "warmup": self.warmup,
            "iterations": self.iterations,
            "input_period": self.input_period,
        }


def world_plan(config: GlooConfig, world_size: int) -> WorldPlan:
    """The plan of one declared world size."""

    if not isinstance(config, GlooConfig):
        raise TypeError("config must be a GlooConfig")
    _require(
        world_size in config.launch.world_sizes,
        f"world size {world_size} is not declared",
    )
    return WorldPlan(
        world_size=world_size,
        threads_per_rank=config.launch.threads_per_rank,
        collective_timeout_seconds=config.launch.collective_timeout_seconds,
        sizes_bytes=config.benchmark.sizes(),
        warmup=config.benchmark.warmup,
        iterations=config.benchmark.iterations,
        input_period=config.benchmark.input_period,
    )


def _rendezvous(value: object) -> str:
    _require(
        type(value) is str and os.path.isabs(value) and value.isprintable(),
        "the rendezvous must be an absolute file path",
    )
    return value


def read_plan(path: Path) -> tuple[WorldPlan, str]:
    """Read the plan file that a rank receives; return the plan and rendezvous."""

    mapping = read_json(path, limit=MAX_PLAN_BYTES, label="plan")
    _require(
        set(mapping) == _PLAN_FIELDS and mapping["schema"] == PLAN_SCHEMA,
        "the plan file does not match its schema",
    )
    _require(type(mapping["sizes_bytes"]) is list, "sizes_bytes must be a list")
    plan = WorldPlan(
        world_size=mapping["world_size"],
        threads_per_rank=mapping["threads_per_rank"],
        collective_timeout_seconds=mapping["collective_timeout_seconds"],
        sizes_bytes=tuple(mapping["sizes_bytes"]),
        warmup=mapping["warmup"],
        iterations=mapping["iterations"],
        input_period=mapping["input_period"],
    )
    return plan, _rendezvous(mapping["rendezvous"])


def read_json(path: Path, *, limit: int, label: str) -> dict[str, object]:
    """Read one bounded strict JSON object from a regular non-symlink file."""

    try:
        value = loads_strict(read_bounded(path, limit=limit, label=label), label=label)
    except KernelLaunchError as error:
        raise GlooAllreduceError(str(error)) from error
    _require(type(value) is dict, f"{label} must hold a JSON object")
    return value


def write_json(path: Path, value: Mapping[str, object]) -> None:
    """Publish one JSON object atomically: write, fsync, then ``os.replace``."""

    payload = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class WorldRun:
    """One finished world: its plan, its settings and each rank's result."""

    plan: WorldPlan
    settings: dict[str, object]
    results: tuple[dict[str, object], ...]
    elapsed_ns: int
    log_bytes: tuple[int, ...]


def _default_command(rank: int, plan: Path, result: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        WORKER_MODULE,
        "--plan",
        str(plan),
        "--rank",
        str(rank),
        "--result",
        str(result),
    ]


def _tail(log: Path) -> str:
    try:
        data = log.read_bytes()[-LOG_TAIL_BYTES:]
    except OSError:
        return ""
    return data.decode("utf-8", "replace").strip()


def _stop(processes: list[subprocess.Popen], grace_seconds: float) -> None:
    """SIGTERM every live rank, SIGKILL the ones left after the grace, reap all."""

    for process in processes:
        if process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + grace_seconds
    for process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            process.wait()


def _terminated(signum: int, frame: object) -> None:
    raise GlooLaunchError(f"the launcher received signal {signum}")


def _supervise(
    processes: list[subprocess.Popen], logs: list[Path], timeout_seconds: float
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        codes = [process.poll() for process in processes]
        for rank, code in enumerate(codes):
            if code not in (None, 0):
                raise GlooLaunchError(
                    f"rank {rank} exited with code {code}; log tail: "
                    f"{_tail(logs[rank])}"
                )
        if all(code == 0 for code in codes):
            return
        if time.monotonic() >= deadline:
            raise GlooTimeoutError(
                f"the world of {len(processes)} ranks passed its "
                f"{timeout_seconds:g} s deadline"
            )
        time.sleep(POLL_SECONDS)


def launch_world(
    plan: WorldPlan,
    *,
    timeout_seconds: float,
    grace_seconds: float,
    command: Callable[[int, Path, Path], list[str]] | None = None,
    workspace: Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> WorldRun:
    """Run one world to the end and return each rank's result.

    ``command`` replaces the worker argv for tests; the launch, the deadline
    and the shutdown stay the same.
    """

    if not isinstance(plan, WorldPlan):
        raise TypeError("plan must be a WorldPlan")
    _require(
        isinstance(timeout_seconds, (int, float)) and 0 < timeout_seconds <= 900,
        "timeout_seconds must be in (0, 900]",
    )
    _require(
        isinstance(grace_seconds, (int, float)) and 0 < grace_seconds <= 60,
        "grace_seconds must be in (0, 60]",
    )
    interface = loopback_interface()
    env = worker_environment(
        os.environ if environment is None else environment,
        interface=interface,
        threads=plan.threads_per_rank,
        root=package_root(),
    )
    build = command or _default_command
    # Each rank runs in the folder, so every path that it receives is absolute.
    folder = Path(
        os.path.abspath(tempfile.mkdtemp(prefix="ai-journey-gloo-", dir=workspace))
    )
    processes: list[subprocess.Popen] = []
    logs = [folder / f"rank-{rank}.log" for rank in range(plan.world_size)]
    results = [folder / f"rank-{rank}.json" for rank in range(plan.world_size)]
    # Only the main thread can install a handler. ``signal.signal`` returns
    # None for a handler that Python did not install; SIG_DFL replaces it.
    installed = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _terminated) if installed else None
    try:
        plan_path = folder / "plan.json"
        # Each rank opens a FileStore on this file; the folder removal deletes it.
        write_json(plan_path, plan.to_mapping(str(folder / RENDEZVOUS_NAME)))
        started = time.perf_counter_ns()
        for rank in range(plan.world_size):
            with logs[rank].open("wb") as log:
                processes.append(
                    subprocess.Popen(
                        build(rank, plan_path, results[rank]),
                        cwd=folder,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        _supervise(processes, logs, timeout_seconds)
        elapsed = time.perf_counter_ns() - started
        records = []
        for rank, path in enumerate(results):
            record = read_json(path, limit=MAX_RESULT_BYTES, label=f"rank {rank}")
            _require(
                record.get("schema") == RESULT_SCHEMA
                and record.get("rank") == rank
                and record.get("world_size") == plan.world_size,
                f"rank {rank} wrote a result of another schema, rank or world",
            )
            records.append(record)
        log_bytes = tuple(log.stat().st_size for log in logs)
        return WorldRun(
            plan=plan,
            settings=gloo_settings(interface, plan.threads_per_rank),
            results=tuple(records),
            elapsed_ns=elapsed,
            log_bytes=log_bytes,
        )
    finally:
        # A second SIGTERM must not cut the shutdown short.
        if installed:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            _stop(processes, grace_seconds)
        finally:
            if installed:
                signal.signal(
                    signal.SIGTERM,
                    signal.SIG_DFL if previous is None else previous,
                )
            shutil.rmtree(folder, ignore_errors=True)
