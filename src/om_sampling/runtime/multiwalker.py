"""Launcher for several walkers sharing one Sidecar (decision D2; docs/protocol.md §7). No torch / OpenMM imports.

    rc = run_walkers(config, n_walkers, outdir, walker_argv, run_id="mw")

walker_argv(k, endpoint, resume_from) -> argv of walker k's MD process (a script that builds its Context and runs
SidecarRunner(..., walker_id=k, endpoint=endpoint, launch=False, resume_from=resume_from) in outdir/w<k>/).

What it does (like an MPI job, without MPI):
  * picks the resume point: the newest checkpoint every walker has (walkers keep their last two checkpoints; a
    crash between walkers writing checkpoint c leaves some at c and some at the previous one);
  * starts the shared Sidecar (sidecar.process.SidecarProcess, durable dir outdir/sidecar) and relaunches it if it
    exits (up to max_relaunches); the walkers notice and resync;
  * starts the walkers; if one exits with an error, kills the others (by the PIDs it started) and the Sidecar, and
    returns that error code: rerunning the same command resumes all of them;
  * when all walkers exit 0 (each sent BYE), waits for the Sidecar to finish;
  * if the Sidecar dies after some walkers have finished, stops the rest (a new Sidecar could not gather them all);
  * SIGTERM / SIGINT stop its children first; walkers get OM_ES_LAUNCHER_PID and stop if the launcher disappears.
Every PID it starts is appended to outdir/pids.txt.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time

from ..sidecar.process import SidecarProcess


def walker_dir(outdir: str, k: int) -> str:
    return os.path.join(outdir, f"w{k}")


def common_resume_step(outdir: str, n_walkers: int):
    """None for a fresh start; else the newest checkpoint step that every walker has."""
    steps = []
    for k in range(n_walkers):
        p = os.path.join(walker_dir(outdir, k), "state.json")
        steps.append(json.load(open(p))["step"] if os.path.exists(p) else None)
    if all(s is None for s in steps):
        return None
    if any(s is None for s in steps):
        raise RuntimeError(f"some walkers have a checkpoint and some not ({steps}); cannot resume them together")
    c = min(steps)
    for k, s in enumerate(steps):
        if s != c and not os.path.exists(os.path.join(walker_dir(outdir, k), f"state_{c}.json")):
            raise RuntimeError(f"walker {k} is at checkpoint {s} and no longer has checkpoint {c}; cannot resume together")
    return c


def run_walkers(config, n_walkers: int, outdir: str, walker_argv, *, run_id: str = "mw", endpoint: str | None = None,
                max_relaunches: int = 3, poll_s: float = 0.5, work_base: str | None = None, env: dict | None = None,
                log=None, sidecar_hook=None) -> int:
    log = log or (lambda m: print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True))
    os.makedirs(outdir, exist_ok=True)
    endpoint = endpoint or f"ipc://@om_es/{run_id}/shared/{os.getpid()}"
    if endpoint.startswith("ipc://") and len(endpoint) - len("ipc://") > 100:
        raise ValueError(f"IPC endpoint name longer than 100 bytes: {endpoint}")
    resume = common_resume_step(outdir, n_walkers)
    log(f"{n_walkers} walkers, run {run_id}, resume from {'fresh start' if resume is None else f'step {resume}'}")
    env = dict(os.environ if env is None else env, OM_ES_LAUNCHER_PID=str(os.getpid()))  # walkers stop if we die
    sc = SidecarProcess(config, os.path.join(outdir, "sidecar"), endpoint, run_id, 0, work_base=work_base)
    procs, relaunches, rc = [], 0, 0

    def on_signal(signum, frame):  # SIGTERM / SIGINT (e.g. a job kill): stop our children before exiting
        raise SystemExit(128 + signum)
    old = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        sc.launch()
        _pid(outdir, sc.pid, "sidecar")
        if sidecar_hook:
            sidecar_hook(sc)
        for k in range(n_walkers):
            d = walker_dir(outdir, k)
            os.makedirs(d, exist_ok=True)
            out = open(os.path.join(d, "walker.log"), "a")
            p = subprocess.Popen(walker_argv(k, endpoint, resume), stdout=out, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env, start_new_session=True)
            out.close()
            procs.append(p)
            _pid(outdir, p.pid, f"walker {k}")
        while True:
            codes = [p.poll() for p in procs]
            bad = [(k, c) for k, c in enumerate(codes) if c not in (None, 0)]
            if bad:
                k, c = bad[0]
                rc = c if c > 0 else 1
                log(f"walker {k} exited with {c}{' (signal %d)' % -c if c < 0 else ''}: stopping the other walkers "
                    "and the sidecar; rerun the same command to resume all walkers")
                break
            if all(c == 0 for c in codes):
                log("all walkers finished")
                sc.stop()
                return 0
            if not sc.alive() and sc.returncode() == 0:
                pass  # a clean end: every walker sent BYE; wait for the walker processes to exit
            elif not sc.alive():
                if any(c == 0 for c in codes):
                    # some walkers have already finished: a new Sidecar's start barrier would wait for them forever
                    # (review P2-3). Stop; the rerun resumes everyone from the newest common checkpoint.
                    rc = 1
                    log(f"sidecar exited (rc {sc.returncode()}) after walkers {[k for k, c in enumerate(codes) if c == 0]} "
                        "had finished: stopping the others; rerun the same command to resume")
                    break
                if relaunches >= max_relaunches:
                    rc = 1
                    log(f"sidecar exited (rc {sc.returncode()}); {relaunches} relaunches used: stopping the walkers")
                    break
                relaunches += 1
                log(f"sidecar exited (rc {sc.returncode()}); relaunch {relaunches}/{max_relaunches}")
                sc.launch()
                _pid(outdir, sc.pid, "sidecar relaunch")
            time.sleep(poll_s)
    except BaseException:
        rc = rc or 1
        raise
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)
        if rc:
            for p in procs:
                if p.poll() is None:
                    os.kill(p.pid, signal.SIGKILL)  # our own child, by PID
                    p.wait()
            sc.kill()
    return rc


def _pid(outdir: str, pid: int, what: str) -> None:
    with open(os.path.join(outdir, "pids.txt"), "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {pid} {what}\n")
