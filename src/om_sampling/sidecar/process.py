"""Launching the Sidecar as a separate OS process from the MD process (v0.3 §5: a real second process, own GC/logs).

Only PIDs launched here are ever signalled (global rule: kill by recorded PID only); every launch is appended to
<outdir>/pids.txt. The worker gets --parent-pid so it exits if the MD process dies.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

from ..spec.config import Config, dump_config
from .state_store import default_workdir

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class SidecarProcess:
    def __init__(self, config: Config, outdir: str, endpoint: str, run_id: str, walker_id: int = 0,
                 python: str = sys.executable, threads: int = 1, work_base: str | None = None):
        """outdir: durable directory (config, logs mirror, pids). The fast work directory is
        sidecar.state_store.default_workdir(outdir, work_base): <work_base, default /dev/shm>/om_es-<user>/<outdir path>,
        so a user-given base is never itself used (or removed) as the work directory."""
        self.outdir, self.endpoint, self.run_id, self.walker_id = outdir, endpoint, run_id, int(walker_id)
        self.workdir = default_workdir(outdir, work_base)
        self.python, self.threads = python, int(threads)
        os.makedirs(outdir, exist_ok=True)
        self.config_path = os.path.join(outdir, "config.yaml")
        dump_config(config, self.config_path)
        self.proc = None
        self.launches = 0

    def launch(self) -> int:
        if self.alive():
            raise RuntimeError(f"sidecar pid {self.proc.pid} is still running")
        env = dict(os.environ)
        env["PYTHONPATH"] = SRC + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[k] = str(self.threads)
        cmd = [self.python, "-m", "om_sampling.sidecar.worker", "--config", self.config_path, "--outdir", self.outdir,
               "--endpoint", self.endpoint, "--run-id", self.run_id, "--walker-id", str(self.walker_id),
               "--parent-pid", str(os.getpid()), "--workdir", self.workdir]
        out = open(os.path.join(self.outdir, "worker.out"), "a")
        self.proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                     start_new_session=True)
        out.close()
        self.launches += 1
        with open(os.path.join(self.outdir, "pids.txt"), "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.proc.pid} launch {self.launches}\n")
        return self.proc.pid

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def returncode(self):
        return None if self.proc is None else self.proc.poll()

    def signal(self, sig: int) -> None:
        """Signal our own child (tests: SIGSTOP / SIGCONT / SIGKILL)."""
        if self.alive():
            os.kill(self.proc.pid, sig)

    def wait(self, timeout: float | None = None):
        return self.proc.wait(timeout) if self.proc else None

    def stop(self, timeout: float = 30.0) -> None:
        """After BYE: wait for a clean exit; kill our own PID if it does not come."""
        if not self.alive():
            return
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            os.kill(self.proc.pid, signal.SIGCONT)  # in case a test left it stopped
            os.kill(self.proc.pid, signal.SIGKILL)
            self.proc.wait()

    def kill(self) -> None:
        if self.alive():
            os.kill(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
