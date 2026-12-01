import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from ai_journey import gloo_launch
from ai_journey.gloo_config import GlooAllreduceError, expected_sha256, load_config
from ai_journey.gloo_launch import (
    RESULT_SCHEMA,
    GlooLaunchError,
    GlooTimeoutError,
    GlooUnavailableError,
    WorldPlan,
    launch_world,
    loopback_interface,
    read_plan,
    require_gloo,
    worker_environment,
    world_plan,
)

ROOT = Path(__file__).resolve().parents[1]
FAKE_WORKER = (
    """
import json, os, signal, sys, time
mode, rank, plan, result, pids = sys.argv[1:6]
rank = int(rank)
with open(os.path.join(pids, str(os.getpid())), "w") as handle:
    handle.write(mode)
world = json.load(open(plan))["world_size"]
if mode == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if mode == "fail" and rank == 1:
    time.sleep(0.2)
    sys.exit(7)
if mode in ("fail", "hang", "stubborn"):
    time.sleep(60)
written = 0 if mode == "wrong" else rank
record = {"schema": "%s", "rank": written, "world_size": world,
          "interface": os.environ["GLOO_SOCKET_IFNAME"],
          "threads": os.environ["OMP_NUM_THREADS"],
          "transport": os.environ.get("GLOO_DEVICE_TRANSPORT")}
with open(result, "w") as handle:
    json.dump(record, handle)
"""
    % RESULT_SCHEMA
)


def gloo_ready():
    try:
        require_gloo()
    except GlooUnavailableError:
        return False
    return True


requires_gloo = pytest.mark.skipif(
    not gloo_ready(), reason="torch.distributed with gloo is not available"
)


def tiny_plan(world_size=2, **changes):
    fields = {
        "world_size": world_size,
        "threads_per_rank": 1,
        "collective_timeout_seconds": 30,
        "sizes_bytes": (1024, 4096, 16384),
        "warmup": 1,
        "iterations": 3,
        "input_period": 251,
    }
    fields.update(changes)
    return WorldPlan(**fields)


def fake_command(tmp_path, mode):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    pids = tmp_path / "pids"
    pids.mkdir(exist_ok=True)

    def command(rank, plan, result):
        return [
            sys.executable,
            str(script),
            mode,
            str(rank),
            str(plan),
            str(result),
        ] + [str(pids)]

    return command, pids


def assert_reaped(pids):
    started = [int(path.name) for path in pids.iterdir()]
    assert started
    for pid in started:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_the_loopback_name_comes_from_the_listed_interfaces():
    assert loopback_interface(lambda: [(1, "lo"), (2, "eth0")]) == "lo"
    assert loopback_interface(lambda: [(1, "lo0"), (2, "en0")]) == "lo0"
    assert loopback_interface(lambda: [(1, "lo"), (2, "lo0")]) == "lo0"
    with pytest.raises(GlooLaunchError, match="no loopback interface"):
        loopback_interface(lambda: [(2, "en0")])


def test_each_rank_gets_the_gloo_and_thread_settings_only():
    base = {
        "PATH": "/bin",
        "PYTHONPATH": "extra",
        "GLOO_DEVICE_TRANSPORT": "TCP",
        "TORCH_GLOO_LAZY_INIT": "1",
        "OMP_NUM_THREADS": "11",
    }
    environment = worker_environment(base, interface="lo", threads=2, root=Path("/r"))

    assert environment["GLOO_SOCKET_IFNAME"] == "lo"
    assert environment["OMP_NUM_THREADS"] == environment["MKL_NUM_THREADS"] == "2"
    assert environment["PYTHONPATH"] == os.pathsep.join(("/r", "extra"))
    assert environment["PATH"] == "/bin"
    assert "GLOO_DEVICE_TRANSPORT" not in environment
    assert "TORCH_GLOO_LAZY_INIT" not in environment
    assert base["OMP_NUM_THREADS"] == "11"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("TORCH_DISTRIBUTED_DEBUG", "DETAIL"),
        ("TORCH_DISTRIBUTED_DEBUG", "info"),
        ("TORCH_DIST_NAN_CHECK", "1"),
        ("TORCH_DISTRIBUTED_USE_TORCHCOMMS", "1"),
        ("TORCH_FR_BUFFER_SIZE", "0"),
        ("TORCH_NCCL_TRACE_BUFFER_SIZE", "4000"),
    ],
)
def test_a_caller_setting_that_changes_each_collective_is_refused(name, value):
    with pytest.raises(GlooLaunchError, match=f"{name}={value} changes"):
        worker_environment(
            {"PATH": "/bin", name: value}, interface="lo", threads=1, root=Path("/r")
        )


def test_the_off_values_of_those_settings_pass_unchanged():
    base = {
        "TORCH_DISTRIBUTED_DEBUG": "off",
        "TORCH_DIST_NAN_CHECK": "0",
        "TORCH_DISTRIBUTED_USE_TORCHCOMMS": "0",
    }
    environment = worker_environment(base, interface="lo", threads=1, root=Path("/r"))

    assert {name: environment[name] for name in base} == base


def test_a_refused_setting_stops_the_launch_before_any_rank_starts(tmp_path):
    command, pids = fake_command(tmp_path, "ok")
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(GlooLaunchError, match="TORCH_DISTRIBUTED_DEBUG=DETAIL"):
        launch_world(
            tiny_plan(2),
            timeout_seconds=60,
            grace_seconds=2,
            command=command,
            workspace=workspace,
            environment={**os.environ, "TORCH_DISTRIBUTED_DEBUG": "DETAIL"},
        )
    assert list(pids.iterdir()) == []
    assert list(workspace.iterdir()) == []


def test_require_gloo_names_what_is_missing():
    def no_torch(name):
        raise ImportError(name)

    class Distributed:
        def __init__(self, available, gloo):
            self._available, self._gloo = available, gloo

        def is_available(self):
            return self._available

        def is_gloo_available(self):
            return self._gloo

    def importer(dist):
        return lambda name: dist

    with pytest.raises(GlooUnavailableError, match="not installed"):
        require_gloo(no_torch)
    with pytest.raises(GlooUnavailableError, match="no torch.distributed"):
        require_gloo(importer(Distributed(False, False)))
    with pytest.raises(GlooUnavailableError, match="no gloo backend"):
        require_gloo(importer(Distributed(True, False)))


def test_the_plan_file_round_trips_and_refuses_another_schema(tmp_path):
    plan = world_plan(load_config(ROOT / "config/day-83-gloo-allreduce.json"), 8)
    path = tmp_path / "plan.json"
    rendezvous = str(tmp_path / "rendezvous")
    gloo_launch.write_json(path, plan.to_mapping(rendezvous))

    assert read_plan(path) == (plan, rendezvous)
    assert plan.sizes_bytes[-1] == 64 << 20
    path.write_text(json.dumps({**plan.to_mapping(rendezvous), "extra": 1}))
    with pytest.raises(GlooAllreduceError, match="schema"):
        read_plan(path)
    path.write_text(json.dumps({**plan.to_mapping(rendezvous), "rendezvous": "r"}))
    with pytest.raises(GlooAllreduceError, match="absolute file path"):
        read_plan(path)
    with pytest.raises(GlooAllreduceError, match="not declared"):
        world_plan(load_config(ROOT / "config/day-83-gloo-allreduce.json"), 3)


def test_a_world_of_fake_ranks_returns_each_result_in_rank_order(tmp_path):
    command, pids = fake_command(tmp_path, "ok")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    environment = {**os.environ, "GLOO_DEVICE_TRANSPORT": "TCP"}

    run = launch_world(
        tiny_plan(4),
        timeout_seconds=60,
        grace_seconds=2,
        command=command,
        workspace=workspace,
        environment=environment,
    )

    assert [record["rank"] for record in run.results] == [0, 1, 2, 3]
    assert {record["interface"] for record in run.results} == {
        run.settings["interface"]
    }
    assert {record["threads"] for record in run.results} == {"1"}
    assert {record["transport"] for record in run.results} == {None}
    assert run.settings["removed"] == ["GLOO_DEVICE_TRANSPORT", "TORCH_GLOO_LAZY_INIT"]
    assert run.elapsed_ns > 0 and len(run.log_bytes) == 4
    assert list(workspace.iterdir()) == []
    assert_reaped(pids)


PLAN_PEEK = (
    """
import json, os, sys
plan, result, rank = sys.argv[1:4]
mapping = json.load(open(plan))
record = {"schema": "%s", "rank": int(rank), "world_size": mapping["world_size"],
          "plan": mapping, "folder": os.path.dirname(os.path.abspath(plan))}
with open(result, "w") as handle:
    json.dump(record, handle)
"""
    % RESULT_SCHEMA
)


def test_the_ranks_meet_through_a_file_in_the_private_folder(tmp_path):
    # A TCP store on rank 0 listened on every interface of the host, and its
    # probed port could be taken first; a file store needs no port at all.
    script = tmp_path / "plan_peek.py"
    script.write_text(PLAN_PEEK, encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    def command(rank, plan, result):
        return [sys.executable, str(script), str(plan), str(result), str(rank)]

    run = launch_world(
        tiny_plan(2),
        timeout_seconds=60,
        grace_seconds=2,
        command=command,
        workspace=workspace,
    )

    for record in run.results:
        assert "port" not in record["plan"] and "address" not in record["plan"]
        assert record["plan"]["rendezvous"] == str(
            Path(record["folder"]) / "rendezvous"
        )
    assert list(workspace.iterdir()) == []


def test_a_relative_workspace_still_gives_each_rank_absolute_paths(
    tmp_path, monkeypatch
):
    command, pids = fake_command(tmp_path, "ok")
    (tmp_path / "workspace").mkdir()
    monkeypatch.chdir(tmp_path)

    run = launch_world(
        tiny_plan(2),
        timeout_seconds=60,
        grace_seconds=2,
        command=command,
        workspace=Path("workspace"),
    )

    assert [record["rank"] for record in run.results] == [0, 1]
    assert list((tmp_path / "workspace").iterdir()) == []
    assert_reaped(pids)


def test_a_failed_rank_stops_the_others_at_once(tmp_path):
    command, pids = fake_command(tmp_path, "fail")
    started = time.monotonic()

    with pytest.raises(GlooLaunchError, match="rank 1 exited with code 7"):
        launch_world(tiny_plan(3), timeout_seconds=60, grace_seconds=2, command=command)

    assert time.monotonic() - started < 20
    assert_reaped(pids)


def test_a_world_past_its_deadline_is_stopped_and_reaped(tmp_path):
    command, pids = fake_command(tmp_path, "hang")
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(GlooTimeoutError, match="passed its 1 s deadline"):
        launch_world(
            tiny_plan(2),
            timeout_seconds=1,
            grace_seconds=2,
            command=command,
            workspace=workspace,
        )

    assert list(workspace.iterdir()) == []
    assert_reaped(pids)


def test_a_rank_that_ignores_sigterm_is_killed_after_the_grace(tmp_path):
    command, pids = fake_command(tmp_path, "stubborn")
    started = time.monotonic()

    with pytest.raises(GlooTimeoutError):
        launch_world(tiny_plan(2), timeout_seconds=1, grace_seconds=1, command=command)

    assert time.monotonic() - started < 20
    assert_reaped(pids)


def test_a_sigterm_to_the_launcher_stops_the_world_and_restores_the_handler(
    tmp_path,
):
    command, pids = fake_command(tmp_path, "hang")
    before = signal.getsignal(signal.SIGTERM)
    timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        with pytest.raises(GlooLaunchError, match="received signal 15"):
            launch_world(
                tiny_plan(2), timeout_seconds=60, grace_seconds=2, command=command
            )
    finally:
        timer.cancel()

    assert signal.getsignal(signal.SIGTERM) == before
    assert_reaped(pids)


def test_a_sigint_to_the_launcher_stops_the_world_and_removes_its_folder(tmp_path):
    command, pids = fake_command(tmp_path, "hang")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            launch_world(
                tiny_plan(2),
                timeout_seconds=60,
                grace_seconds=2,
                command=command,
                workspace=workspace,
            )
    finally:
        timer.cancel()

    assert list(workspace.iterdir()) == []
    assert_reaped(pids)


def test_a_result_file_of_another_rank_is_refused(tmp_path):
    command, pids = fake_command(tmp_path, "wrong")

    with pytest.raises(GlooAllreduceError, match="rank 1 wrote a result of another"):
        launch_world(tiny_plan(2), timeout_seconds=60, grace_seconds=2, command=command)
    assert_reaped(pids)


@requires_gloo
def test_a_real_two_rank_gloo_world_sums_every_result_exactly(tmp_path):
    plan = tiny_plan(2)
    run = launch_world(plan, timeout_seconds=120, grace_seconds=5, workspace=tmp_path)

    for record in run.results:
        assert record["backend"] == "gloo"
        assert record["timer"] == "time.perf_counter_ns"
        assert record["interface"] == run.settings["interface"]
        assert record["torch_threads"] == 1
        assert [size["bytes"] for size in record["sizes"]] == list(plan.sizes_bytes)
        for size in record["sizes"]:
            assert len(size["samples_ns"]) == plan.iterations
            assert all(type(value) is int and value > 0 for value in size["samples_ns"])
            assert size["checked_results"] == plan.warmup + plan.iterations
            assert size["mismatched_results"] == size["mismatched_elements"] == 0
            assert size["output_sha256"] == expected_sha256(
                2, size["bytes"] // 4, plan.input_period
            )
    assert list(tmp_path.iterdir()) == []
