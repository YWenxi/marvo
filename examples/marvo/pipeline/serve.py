"""sglang server lifecycle + stale-process cleanup for the v2 pipeline.

Python port of v1's ``launch_serve.sh`` / ``stop_serve.sh`` plus the
stale-ray/sglang cleanup the per-phase bash scripts did. The cleanup patterns
are deliberately narrow so they can NEVER match the orchestrator's own
cmdline (``python3 -m examples.marvo.entrypoints.run ...``):

  * ``pkill -9 sglang``             — sglang worker procs (comm match);
  * ``pkill -9 -f sglang.launch_server`` — the HTTP front-end that owns the
    port (its comm is plain ``python``, so a name match alone misses it and a
    stale server keeps the port bound -> next launch dies on EADDRINUSE);
  * ``pkill -9 -f ray::``           — ray worker procs;
  * ``pkill -9 -f entrypoints/train_agent`` — slime training workers (both
    train_agent.py and train_agent_async.py; the '.py' suffix would miss the
    async variant). The orchestrator runs ``entrypoints/run.py``, so this
    cannot self-kill (v1 needed this narrowing too: a bare ``pkill -f slime``
    self-killed the bash launcher whose path contains 'slime-rzero').

Serve flags come from the model plugin's ``default_serve`` merged under the
config's per-side ``serve`` overrides — no per-model YAML files anymore.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_quiet(cmd: list[str]) -> None:
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def cleanup_stale(ports: tuple[int, ...] = (30001, 30002, 32001, 32002)) -> None:
    """Kill stale ray/sglang/training processes and wait for ``ports`` to free.

    Fleet workers run on dynamic free ports (see _free_port) — the pkill
    patterns above reap them by name; only the fixed API ports (30001/30002)
    and router Prometheus ports (port+2000) need explicit freeing."""
    logger.info("cleanup_stale: stopping ray + sglang + training workers")
    _run_quiet(["ray", "stop", "--force"])
    _run_quiet(["pkill", "-9", "sglang"])
    _run_quiet(["pkill", "-9", "-f", "sglang.launch_server"])
    _run_quiet(["pkill", "-9", "-f", "sglang_router.launch_router"])
    _run_quiet(["pkill", "-9", "-f", "ray::"])
    _run_quiet(["pkill", "-9", "-f", "entrypoints/train_agent"])
    time.sleep(2)
    for port in ports:
        wait_port_free(port, timeout=30)
    wait_vram_drained()


def _gpu_memory_used_mib() -> list[int] | None:
    """Per-GPU used MiB, or None when nvidia-smi fails (NVML wedge)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False, timeout=30,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    try:
        return [int(x.strip()) for x in out.stdout.strip().splitlines() if x.strip()]
    except ValueError:
        return None


def wait_vram_drained(max_per_gpu_mib: int = 1000, poll_s: int = 10) -> None:
    """Block until every GPU holds < ``max_per_gpu_mib`` MiB.

    Ports freeing is NOT enough between phases: a SIGKILLed sglang rank can
    pin VRAM for minutes while the driver reaps its context (observed
    2026-09-04: a leftover eval rank held 10.7 GiB for ~9 min; the next
    fleet's static pool fit alongside it at startup, then OOMed mid-decode
    on an 890 MiB activation spike, killing 2 of 4 fleet workers). Never
    launches the next phase against undrained memory — waits (and logs)
    instead, since proceeding is what produces the mid-serving OOM."""
    waited = 0
    while True:
        used = _gpu_memory_used_mib()
        if used is None:
            logger.warning("wait_vram_drained: nvidia-smi unavailable (NVML wedge?), retrying")
        elif max(used, default=0) < max_per_gpu_mib:
            if waited:
                logger.info("wait_vram_drained: GPUs drained after %ds", waited)
            return
        elif waited % 60 == 0:
            logger.info("wait_vram_drained: waiting on VRAM %s MiB", used)
        time.sleep(poll_s)
        waited += poll_s


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((host, port)) == 0


def _free_port() -> int:
    """An OS-assigned free TCP port. Fleet workers use these: fixed offset
    schemes (port+1, port+100+i) all collide when two fleets coexist on
    consecutive API ports (measured 2026-09-02: solver 30101-30106 vs
    challenger 30102-30103 — and the readiness probe then passed against the
    WRONG server since it cannot distinguish same-model workers)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_:
        s_.bind(("127.0.0.1", 0))
        return s_.getsockname()[1]


def _serving_models(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def wait_port_free(port: int, timeout: int = 30) -> None:
    """Kill whatever LISTENs on ``port`` and wait until it is actually free.

    Needed between phases: the sglang HTTP front-end (comm ``python``) is not
    matched by ``pkill sglang`` and can hold the port into the next launch.
    """
    for _ in range(timeout):
        if not _port_open(port):
            return
        pids = subprocess.run(
            ["lsof", "-t", "-i", f"TCP:{port}", "-sTCP:LISTEN"],
            capture_output=True, text=True, check=False,
        ).stdout.split()
        for pid in pids:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass
        time.sleep(1)
    if _port_open(port):
        raise RuntimeError(f"port {port} still in use after {timeout}s of cleanup")


def wait_serving(api_url: str, timeout: int = 600, log_file: str | Path | None = None,
                 proc: subprocess.Popen | None = None) -> None:
    """Block until ``api_url/models`` answers (600s: multi-replica loads are slow).

    ``proc`` (optional): the server process — fail fast if it dies during the
    wait instead of sitting out the full timeout."""
    for _ in range(timeout):
        try:
            with urllib.request.urlopen(f"{api_url}/models", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"server process pid={proc.pid} exited rc={proc.returncode} "
                f"before becoming ready"
                + (f"; check {log_file}" if log_file else "")
            )
        time.sleep(1)
    raise RuntimeError(
        f"server at {api_url} did not come up in {timeout}s"
        + (f"; check {log_file}" if log_file else "")
    )


def _log_has_eaddrinuse(log_file: Path) -> bool:
    """Whether the server log's tail shows the transient port race.

    Phase transitions ``cleanup_stale()`` and relaunch within seconds; the
    killed processes' torch TCPStore ports (30xxx) can still be bound when the
    new server's dp workers init, and the launch then dies with EADDRINUSE.
    The port frees in ~1-2 min, so this is the one launch failure worth
    retrying in place."""
    try:
        with open(log_file, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 65536))
            return b"EADDRINUSE" in f.read()
    except OSError:
        return False


class ServedModel:
    """An sglang server launched as a detached subprocess.

    Launched DIRECTLY via ``python -m sglang.launch_server`` (NOT the
    sglang_router combined launcher, whose Rust gateway mis-health-checks the
    replicas on this version) with ``--host 127.0.0.1`` (loopback-only; also
    dodges the HTTP_PROXY warmup self-kill bug — see v1's launch_serve.sh).

    FLEET MODE (serve_flags ``fleet``: int, or "auto" = gpus//2): launches N
    independent ``launch_server`` processes (dp = gpus/N each) on ports
    port+1..port+N, then an ``sglang_router.launch_router`` on ``port`` with
    ``--worker-urls``. Rationale (measured 2026-09-01/02): the mm
    preprocessing gate (``mm_max_concurrent_calls=32``) is a semaphore on the
    TokenizerManager — ONE per server process, shared by all its dp replicas
    — so a single dp8 server funnels all image work through 32 slots, which
    is what knees strict multi-turn eval/collection at ~32 client workers.
    N servers = N independent 32-wide gates. Slime's training rollout escapes
    the same wall the same way (one engine process per TP group behind its
    router).
    """

    def __init__(
        self,
        *,
        gpu_list: str,
        model_path: str,
        port: int,
        serve_flags: dict[str, Any],
        pid_file: str | Path,
        log_file: str | Path,
    ):
        self.gpu_list = gpu_list
        self.model_path = model_path
        self.port = port
        self.serve_flags = dict(serve_flags)
        self.pid_file = Path(pid_file)
        self.log_file = Path(log_file)
        self.process: subprocess.Popen | None = None  # fleet=1: the server
        self.fleet_procs: list[subprocess.Popen] = []  # fleet>1: workers + router
        self.fleet = self._resolve_fleet()

    def _resolve_fleet(self) -> int:
        raw = self.serve_flags.pop("fleet", 1)
        num_gpus = len(self.gpu_list.split(","))
        fleet = max(1, num_gpus // 2) if str(raw) == "auto" else int(raw)
        if fleet > 1 and num_gpus % fleet != 0:
            raise ValueError(
                f"fleet={fleet} does not divide num_gpus={num_gpus} "
                f"(gpu_list={self.gpu_list})"
            )
        return fleet

    @property
    def api_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def _server_cmd(self, gpu_slice: str, port: int) -> list[str]:
        flags = {
            k: v for k, v in self.serve_flags.items()
            if k not in ("model-path", "port", "host", "dp-size", "tp-size",
                         "router-policy", "vlm-cache-size-mb")
        }
        cmd = ["python", "-m", "sglang.launch_server"]
        for k, v in flags.items():
            cmd += [f"--{k}", str(v)]
        cmd += [
            "--model-path", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        n = len(gpu_slice.split(","))
        tp = int(self.serve_flags.get("tp-size", 1))
        if tp > 1:
            # Tensor-parallel layout (e.g. the tp4-vs-tp4 collection test):
            # one model shard per GPU group, dp for any remainder. Default
            # (tp=1) keeps the legacy dp-per-slice behavior.
            if n % tp != 0:
                raise ValueError(f"tp-size={tp} does not divide slice of {n} GPUs")
            cmd += ["--tp-size", str(tp), "--dp-size", str(n // tp)]
        else:
            cmd += ["--dp-size", str(n)]
        return cmd

    def _spawn(self, cmd: list[str], gpu_slice: str, log_file: Path) -> subprocess.Popen:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_slice
        # Serve-side mm embedding cache (grow-on-demand LRU, OUTSIDE the
        # static pool): sglang's default is 100 MB — deep pyvision episodes
        # (up to 20 hi-res images, ~29 MB embedding each) thrash it
        # instantly, forcing a full ViT re-encode of every accumulated image
        # on EVERY turn (O(turns^2) mm work; measured 2026-09-18 on the 7B-RL
        # run: 4081 cache-full warnings on one worker, decode starved to 300
        # tok/s vs 574 with cool cache). vlm-cache-size-mb is consumed here
        # (env-only knob in this sglang version), never passed as a CLI flag.
        vlm_cache_mb = self.serve_flags.get("vlm-cache-size-mb")
        if vlm_cache_mb is not None:
            env["SGLANG_VLM_CACHE_SIZE_MB"] = str(vlm_cache_mb)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_file, "ab")
        return subprocess.Popen(
            cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def _launch_fleet(self) -> None:
        gpus = self.gpu_list.split(",")
        per = len(gpus) // self.fleet
        slices = [",".join(gpus[i * per : (i + 1) * per]) for i in range(self.fleet)]
        # Dynamic free ports — see _free_port for why fixed offsets collide.
        worker_ports = [_free_port() for _ in range(self.fleet)]
        self._worker_ports = worker_ports
        for i, (sl, wp) in enumerate(zip(slices, worker_ports)):
            logger.info(
                "serve fleet: worker %d/%d on GPUs [%s] port %d (dp=%d)",
                i + 1, self.fleet, sl, wp, per,
            )
            self.fleet_procs.append(
                self._spawn(self._server_cmd(sl, wp), sl,
                            Path(f"{self.log_file}.fleet{i}"))
            )
        policy = self.serve_flags.get("router-policy", "round_robin")
        # Every router installs a Prometheus exporter on the SAME default
        # port — a second fleet router in the same phase (collection runs two)
        # panics with EADDRINUSE. Give each its own (port+2000).
        router_cmd = [
            "python", "-m", "sglang_router.launch_router",
            "--host", "127.0.0.1", "--port", str(self.port),
            "--policy", str(policy),
            "--prometheus-port", str(self.port + 2000),
            "--worker-urls", *[f"http://127.0.0.1:{p}" for p in worker_ports],
        ]
        logger.info("serve fleet: router on port %d (policy=%s) -> %s",
                    self.port, policy, worker_ports)
        self.fleet_procs.append(
            self._spawn(router_cmd, "", Path(f"{self.log_file}.router"))
        )
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        self.pid_file.write_text(json.dumps([p.pid for p in self.fleet_procs]))

    def launch(self) -> None:
        # Fail fast if something already answers on this port: the readiness
        # probe cannot tell a stale server from ours, so a leftover would
        # silently serve all our traffic while our own launch dies.
        if _serving_models(self.port):
            raise RuntimeError(
                f"port {self.port} is already serving /v1/models — a stale "
                f"server survived cleanup. Kill it first."
            )
        if self.fleet > 1:
            logger.info("serve: fleet=%d launching %s on GPUs [%s] port %d -> %s",
                        self.fleet, self.model_path, self.gpu_list, self.port,
                        self.log_file)
            self._launch_fleet()
            return
        num_gpus = len(self.gpu_list.split(","))
        cmd = self._server_cmd(self.gpu_list, self.port)
        logger.info(
            "serve: launching %s on GPUs [%s] port %d (dp=%d) -> %s",
            self.model_path, self.gpu_list, self.port, num_gpus, self.log_file,
        )
        self.process = self._spawn(cmd, self.gpu_list, self.log_file)
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        self.pid_file.write_text(str(self.process.pid))
        logger.info("serve: pid=%d log=%s", self.process.pid, self.log_file)

    def wait_ready(self, timeout: int = 600) -> None:
        """Wait for the server; relaunch in place on the transient port race.

        If the freshly-launched process dies with EADDRINUSE (killed
        predecessors' TCPStore ports not yet released), wait 60s and relaunch
        — up to 3 tries. Any other early death re-raises immediately.
        Fleet mode: wait for EVERY worker, then the router."""
        if self.fleet > 1:
            for i, proc in enumerate(self.fleet_procs[:-1]):
                wait_serving(f"http://127.0.0.1:{self._worker_ports[i]}/v1",
                             timeout=timeout, proc=proc,
                             log_file=f"{self.log_file}.fleet{i}")
            wait_serving(self.api_url, timeout=120, proc=self.fleet_procs[-1],
                         log_file=f"{self.log_file}.router")
            return
        for attempt in range(1, 4):
            try:
                wait_serving(self.api_url, timeout=timeout, log_file=self.log_file,
                             proc=self.process)
                return
            except RuntimeError:
                retryable = (
                    attempt < 3
                    and self.process is not None
                    and self.process.poll() is not None
                    and _log_has_eaddrinuse(self.log_file)
                )
                if not retryable:
                    raise
                logger.warning(
                    "serve: %s died on EADDRINUSE (port race after cleanup); "
                    "relaunching in 60s (attempt %d/3)",
                    self.model_path, attempt + 1,
                )
                self.stop()
                time.sleep(60)
                self.launch()

    def stop(self) -> None:
        """SIGTERM -> SIGKILL the server(s), then make sure ports are released."""
        if self.fleet > 1:
            procs = list(self.fleet_procs)
            if not procs and self.pid_file.is_file():
                try:
                    procs = [int(p) for p in json.loads(self.pid_file.read_text())]
                except (ValueError, json.JSONDecodeError):
                    procs = []
            for p in procs:
                try:
                    if isinstance(p, subprocess.Popen):
                        p.terminate()
                    else:
                        os.kill(p, signal.SIGTERM)
                except (ProcessLookupError, OSError):
                    pass
            time.sleep(5)
            for p in procs:
                try:
                    if isinstance(p, subprocess.Popen):
                        if p.poll() is None:
                            p.kill()
                    else:
                        os.kill(p, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
            self.fleet_procs = []
            self.pid_file.unlink(missing_ok=True)
            wait_port_free(self.port, timeout=30)
            for wp in getattr(self, "_worker_ports", []):
                wait_port_free(wp, timeout=30)
            return
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=30)
            self.process = None
        elif self.pid_file.is_file():
            try:
                pid = int(self.pid_file.read_text().strip())
            except ValueError:
                pid = None
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.pid_file.unlink(missing_ok=True)
        wait_port_free(self.port, timeout=30)

    def __enter__(self) -> "ServedModel":
        self.launch()
        self.wait_ready()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


__all__ = [
    "ServedModel",
    "cleanup_stale",
    "wait_port_free",
    "wait_serving",
    "wait_vram_drained",
    "REPO_ROOT",
]
