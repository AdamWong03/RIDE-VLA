"""Exercise evaluation process lifetimes without a policy, simulator or GPU."""

import os
import socket
import tempfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from aefd.eval import cluster
from aefd.eval.libero_plus import parse_args
from tests.test_eval_protocol import arguments


def test_shards_limit_cpu_threads_without_overriding_the_environment(tmp_path, monkeypatch):
    popen = Mock()
    monkeypatch.setattr(cluster.subprocess, "Popen", popen)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    for role in ("shard", "server"):
        cluster.spawn([], [role], gpu=0, log=tmp_path / role)
        env = popen.call_args.kwargs["env"]
        assert env["OMP_NUM_THREADS"] == "2"
        assert env.get("OPENBLAS_NUM_THREADS") == ("1" if role == "shard" else None)


def test_late_shards_can_connect_to_an_empty_queue(monkeypatch):
    server = cluster.Server(policy=None, shards=2)
    select = server.selector.select
    events = iter(("idle", "join", "disconnect") * 2)

    def poll(timeout):
        event = next(events)
        if event == "idle":
            return []
        if event == "join":
            # A shard may find no work and disconnect before the next one starts.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(str(path))
        return select(timeout)

    monkeypatch.setattr(server.selector, "select", poll)
    with cluster._socket_directory() as directory:
        path = directory / "gpu0.sock"
        assert server.run(path, timeout=5) == 0
        assert not path.exists()
    assert server.accepted == 2
    assert not directory.exists()


def test_long_tmpdir_cleans_both_socket_directories(tmp_path, monkeypatch):
    long_path = tmp_path / ("long" * 30)
    long_path.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(long_path))
    with cluster._socket_directory() as directory:
        assert len(os.fsencode(directory / "gpu11.sock")) <= 100
        assert directory.is_dir()
    assert not list(long_path.iterdir())
    assert not directory.exists()


@pytest.mark.parametrize("fail", [False, True])
def test_orchestrate_cleans_up_when_launching_server_and_shards(tmp_path, monkeypatch, fail):
    args = arguments(tmp_path)
    args.gpus, args.shards = 1, 3
    launched = []

    def spawn(children, command, **kwargs):
        role, *options = command
        if fail and role == "shard":
            raise OSError("failed to spawn")
        child = Mock()
        child.poll.return_value = None if fail else 0
        child.wait.return_value = 0
        children.append(child)
        launched.append((role, parse_args(options), child))

    monkeypatch.setattr(cluster, "spawn", spawn)
    if fail:
        with pytest.raises(OSError, match="failed to spawn"):
            cluster.orchestrate(args, [])
        launched[0][2].terminate.assert_called_once()
    else:
        assert cluster.orchestrate(args, []) == 0
        assert [r for r, _, _ in launched] == ["server", "shard", "shard", "shard"]
        assert len({a.socket for _, a, _ in launched}) == 1
    _, server, child = launched[0]
    assert server.shards == args.shards
    assert not Path(server.socket).parent.exists()
    assert child.wait.called


def test_successful_second_benchmark_does_not_hide_first_failure(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    args.libero_home = str(tmp_path / "libero")
    call = Mock(side_effect=[3, 0])
    monkeypatch.setattr(cluster.subprocess, "call", call)
    assert cluster.both(args) == 3
    assert call.call_count == 2


def test_shards_respect_the_allocated_devices(tmp_path, monkeypatch):
    popen = Mock()
    monkeypatch.setattr(cluster.subprocess, "Popen", popen)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    cluster.spawn([], ["shard"], gpu=1, log=tmp_path / "shard")
    env = popen.call_args.kwargs["env"]
    assert env["CUDA_VISIBLE_DEVICES"] == env["MUJOCO_EGL_DEVICE_ID"] == "5"
