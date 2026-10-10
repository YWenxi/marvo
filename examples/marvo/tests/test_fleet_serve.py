"""Fleet-mode serving: N independent sglang servers behind a router.

Workers bind OS-assigned free ports (fixed offset schemes collide when two
fleets coexist on consecutive API ports — measured: solver fleet 30101-30106
vs challenger fleet 30102-30103, and the readiness probe passed against the
WRONG same-model worker).

The mm preprocessing gate (mm_max_concurrent_calls=32) is per-server-process,
so a single dp8 server knees strict multi-turn workloads at ~32 client workers
while N dp2 servers behind a router give N independent gates. These tests pin
the fleet topology math WITHOUT launching real servers (spawn/wait patched).
"""

from __future__ import annotations

import json
import subprocess

import pytest

from examples.marvo.pipeline import serve as serve_mod
from examples.marvo.pipeline.serve import ServedModel


def _make(fleet, gpu_list="0,1,2,3,4,5,6,7", port=30001, extra_flags=None):
    flags = {"mem-fraction-static": 0.75, "max-running-requests": 128,
             "fleet": fleet, **(extra_flags or {})}
    return ServedModel(
        gpu_list=gpu_list, model_path="/tmp/fake-model", port=port,
        serve_flags=flags, pid_file="/tmp/test_fleet.pid",
        log_file="/tmp/test_fleet.log",
    )


def test_fleet_auto_is_gpus_over_2():
    assert _make("auto").fleet == 4            # 8 GPUs -> 4 x dp2
    assert _make("auto", gpu_list="0,1,2,3,4,5").fleet == 3   # 6 -> 3 x dp2
    assert _make("auto", gpu_list="0,1").fleet == 1           # 2 -> single
    assert _make(1).fleet == 1
    assert _make(4).fleet == 4


def test_fleet_must_divide_gpus():
    with pytest.raises(ValueError, match="does not divide"):
        _make(3)  # 8 GPUs % 3 != 0


def test_fleet_keys_never_reach_sglang():
    m = _make(4, extra_flags={"router-policy": "round_robin"})
    cmd = m._server_cmd("0,1", 30002)
    assert "--fleet" not in cmd and "--router-policy" not in cmd
    assert cmd[cmd.index("--dp-size") + 1] == "2"
    assert cmd[cmd.index("--port") + 1] == "30002"


def test_tp_size_layout():
    # tp4 on a 4-GPU slice: one tp4 server, dp 1 — the tp4-vs-tp4 collection
    # layout. tp-size itself must never reach sglang as a bare flag.
    m = _make(1, gpu_list="0,1,2,3", extra_flags={"tp-size": 4})
    cmd = m._server_cmd("0,1,2,3", 30002)
    assert "--tp-size" in cmd and cmd[cmd.index("--tp-size") + 1] == "4"
    assert cmd[cmd.index("--dp-size") + 1] == "1"
    # tp smaller than the slice: dp picks up the remainder (tp2 x dp2).
    m2 = _make(1, gpu_list="0,1,2,3", extra_flags={"tp-size": 2})
    cmd2 = m2._server_cmd("0,1,2,3", 30002)
    assert cmd2[cmd2.index("--tp-size") + 1] == "2"
    assert cmd2[cmd2.index("--dp-size") + 1] == "2"
    # tp=1 (or absent): legacy dp-per-slice, no --tp-size emitted.
    m3 = _make(1, gpu_list="0,1,2,3", extra_flags={"tp-size": 1})
    cmd3 = m3._server_cmd("0,1,2,3", 30002)
    assert "--tp-size" not in cmd3 and cmd3[cmd3.index("--dp-size") + 1] == "4"
    # non-dividing tp is rejected.
    with pytest.raises(ValueError, match="does not divide"):
        _make(1, gpu_list="0,1,2,3", extra_flags={"tp-size": 3})._server_cmd("0,1,2,3", 30002)


def test_fleet_launch_topology(monkeypatch, tmp_path):
    spawned = []

    class FakeProc(subprocess.Popen):
        pid = 1234

        def __init__(self): pass  # no real process
        def terminate(self): pass
        def kill(self): pass
        def poll(self): return 0
        def wait(self, timeout=None): return 0

    monkeypatch.setattr(ServedModel, "_spawn",
                        lambda self, cmd, gpus, log: spawned.append((cmd, gpus)) or FakeProc())
    monkeypatch.setattr(serve_mod, "_serving_models", lambda port: False)
    monkeypatch.setattr(serve_mod, "wait_serving", lambda *a, **k: None)
    monkeypatch.setattr(serve_mod, "wait_port_free", lambda *a, **k: None)
    monkeypatch.setattr(serve_mod.time, "sleep", lambda s: None)

    m = _make("auto")  # 8 GPUs -> 4 x dp2 + router
    m.log_file = tmp_path / "fleet.log"
    m.pid_file = tmp_path / "fleet.pid"
    m.launch()
    m.wait_ready()

    workers = [(c, g) for c, g in spawned if "sglang.launch_server" in " ".join(c)]
    routers = [(c, g) for c, g in spawned if "sglang_router.launch_router" in " ".join(c)]
    assert len(workers) == 4 and len(routers) == 1
    # GPU slices are contiguous dp2 pairs; worker ports are dynamic free
    # ports (never the API ports, all distinct).
    assert [g for _, g in workers] == ["0,1", "2,3", "4,5", "6,7"]
    wports = [int(cmd[cmd.index("--port") + 1]) for cmd, _ in workers]
    assert len(set(wports)) == 4
    assert not ({30001, 30002} & set(wports))
    for cmd, _ in workers:
        assert cmd[cmd.index("--dp-size") + 1] == "2"
    rcmd = routers[0][0]
    assert rcmd[rcmd.index("--port") + 1] == "30001"      # router owns the API port
    urls = [rcmd[i + 1] for i, v in enumerate(rcmd) if v == "--worker-urls"]
    assert urls[0] == f"http://127.0.0.1:{wports[0]}"
    assert f"http://127.0.0.1:{wports[-1]}" in rcmd
    # per-router Prometheus port (default collides across two fleets,
    # measured: challenger router panicked EADDRINUSE 2026-09-02)
    assert rcmd[rcmd.index("--prometheus-port") + 1] == "32001"
    # pid file records all 5 pids for stop-from-pidfile recovery
    assert json.loads(m.pid_file.read_text()) == [1234] * 5
    m.stop()  # must not raise; frees port and port+100+i


def test_single_server_path_unchanged(monkeypatch, tmp_path):
    spawned = []

    class FakeProc(subprocess.Popen):
        pid = 99

        def __init__(self): pass  # no real process
        def terminate(self): pass
        def kill(self): pass
        def poll(self): return 0
        def wait(self, timeout=None): return 0

    monkeypatch.setattr(ServedModel, "_spawn",
                        lambda self, cmd, gpus, log: spawned.append(cmd) or FakeProc())
    monkeypatch.setattr(serve_mod, "_serving_models", lambda port: False)
    monkeypatch.setattr(serve_mod, "wait_serving", lambda *a, **k: None)
    monkeypatch.setattr(serve_mod, "wait_port_free", lambda *a, **k: None)
    monkeypatch.setattr(serve_mod.time, "sleep", lambda s: None)

    m = _make(1)
    m.log_file = tmp_path / "s.log"
    m.pid_file = tmp_path / "s.pid"
    m.launch()
    m.wait_ready()
    assert len(spawned) == 1
    cmd = spawned[0]
    assert cmd[cmd.index("--dp-size") + 1] == "8"     # whole box, as before
    assert cmd[cmd.index("--port") + 1] == "30001"
    assert m.api_url == "http://127.0.0.1:30001/v1"
    m.stop()
