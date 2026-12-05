"""Background checkpoint writing (docs/design_async_checkpoint.md; user 2026-11-06: C1 default on, C2 compact
state.json, C3 nobody else running openmm-ES). Strict WT-MetaD + Sidecar on the analytic double well, Reference
platform (async_ckpt_case.py; no GPU, no PLUMED). Exact comparisons (Reference is deterministic, same API calls):

  V1  async (default) == async_checkpoint=False: final positions / velocities, colvar.dat, bias_versions.jsonl,
      hills.jsonl and state.json (minus its wall-clock "written") identical.
  V2  a write that fails (checkpoint 300) is raised as RuntimeError at the next join, naming the step; the newest
      state.json on disk is then the previous checkpoint (225), and resuming from it reproduces the uninterrupted run.
  V3  kill -9 of the MD process while the write of checkpoint 300 is in flight (after the .chk rename, before
      state.json): state.json is still 225; resuming reproduces the uninterrupted run.
  V4  the state is serialised when the checkpoint is taken: changing the pending buffer and the table after
      _checkpoint returned (while the writer is held) does not reach the file.
"""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

import async_ckpt_case as C
from conftest import OUT

pytestmark = [pytest.mark.crash]
BASE = os.path.join(OUT, "async_checkpoint")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "src"))


@pytest.fixture(scope="module")
def ref():
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    config = C.cfg()
    d = C.outdir(BASE, "ref_async")
    pa, mt, ctx = C.setup(config)
    C.runner(SidecarRunner, ctx, pa, mt, d, config).run(C.TOTAL)
    return {"dir": d, "pv": C.final(ctx), "cfg": config}


def _check(ref, d, pv, what):
    r = C.same_run(ref["dir"], ref["pv"], d, pv)
    print(f"  {what}: {r}")
    assert r == {"dpos": 0.0, "dvel": 0.0, "colvar.dat": True, "bias_versions.jsonl": True, "hills.jsonl": True}


def test_v1_async_equals_sync(ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    d = C.outdir(BASE, "sync")
    pa, mt, ctx = C.setup(ref["cfg"])
    C.runner(SidecarRunner, ctx, pa, mt, d, ref["cfg"], async_checkpoint=False).run(C.TOTAL)
    print()
    _check(ref, d, C.final(ctx), "async vs sync")
    assert C.state(ref["dir"]) == C.state(d)
    text = C.read(os.path.join(ref["dir"], "state.json"))
    assert "\n" not in text.strip(), "state.json is compact (C2)"
    print(f"  state.json identical apart from 'written'; compact, {len(text)} bytes")


def test_v2_write_failure(ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    d = C.outdir(BASE, "fail")
    pa, mt, ctx = C.setup(ref["cfg"])

    class R(SidecarRunner):
        def _write_checkpoint(self, step, name, data, text, *rest):  # 2026-11-27: C2 adds arrays
            if step == 300:
                raise OSError(28, "No space left on device (injected)")
            super()._write_checkpoint(step, name, data, text, *rest)

    with pytest.raises(RuntimeError, match="writing checkpoint 300 in the background failed") as ei:
        C.runner(R, ctx, pa, mt, d, ref["cfg"]).run(C.TOTAL)
    assert isinstance(ei.value.__cause__, OSError)
    st = json.load(open(os.path.join(d, "state.json")))
    print(f"\n  injected failure at 300 -> {ei.value}\n  state.json step {st['step']}")
    assert st["step"] == 225
    del ctx, pa, mt
    pa, mt, ctx = C.setup(ref["cfg"], positions=False)
    C.runner(SidecarRunner, ctx, pa, mt, d, ref["cfg"]).run(C.TOTAL)
    _check(ref, d, C.final(ctx), "resume after the failed write")


CHILD = r'''
import os, sys, time
sys.path[:0] = [{src!r}, {tests!r}, {here!r}]
import async_ckpt_case as C
from om_sampling.runtime.openmm_torchforce import SidecarRunner
marker = {marker!r}

class R(SidecarRunner):
    def _write_checkpoint(self, step, name, data, text, *rest):  # 2026-11-27: C2 adds arrays
        if step != 300:
            return super()._write_checkpoint(step, name, data, text, *rest)
        with open(os.path.join(self.outdir, name + ".tmp"), "wb") as fh:
            fh.write(data)
        os.replace(os.path.join(self.outdir, name + ".tmp"), os.path.join(self.outdir, name))
        open(marker, "w").write(str(os.getpid()))
        time.sleep(600)   # killed here: .chk of 300 renamed, state.json still 225

config = C.cfg()
pa, mt, ctx = C.setup(config)
C.runner(R, ctx, pa, mt, {d!r}, config).run(C.TOTAL)
'''


def test_v3_kill9_during_write(ref):
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    d = C.outdir(BASE, "kill9")
    marker = os.path.join(BASE, "kill9.marker")
    if os.path.exists(marker):
        os.remove(marker)
    script = os.path.join(BASE, "kill9_child.py")
    open(script, "w").write(CHILD.format(src=SRC, tests=os.path.dirname(HERE), here=HERE, marker=marker, d=d))
    proc = subprocess.Popen([sys.executable, script], stdout=open(os.path.join(BASE, "kill9_child.log"), "w"),
                            stderr=subprocess.STDOUT)
    t0 = time.time()
    while not os.path.exists(marker):
        assert proc.poll() is None, f"child exited early (rc {proc.returncode}), see kill9_child.log"
        assert time.time() - t0 < 900, "child never reached the write of checkpoint 300"
        time.sleep(0.5)
    time.sleep(1.0)   # the main thread keeps integrating meanwhile (the writer sleeps)
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait()
    st = json.load(open(os.path.join(d, "state.json")))
    leftovers = sorted(f for f in os.listdir(d) if f.startswith("checkpoint_"))
    print(f"\n  killed pid {proc.pid} (rc {proc.returncode}) during the write of 300: state.json step {st['step']}, "
          f"files {leftovers}")
    assert proc.returncode == -signal.SIGKILL and st["step"] == 225 and "checkpoint_300.chk" in leftovers
    time.sleep(2.0)   # the killed MD's Sidecar exits through --parent-pid
    pa, mt, ctx = C.setup(ref["cfg"], positions=False)
    C.runner(SidecarRunner, ctx, pa, mt, d, ref["cfg"]).run(C.TOTAL)
    _check(ref, d, C.final(ctx), "resume after kill -9 mid-write")


def test_v4_snapshot_isolation(ref):
    import threading
    from om_sampling.runtime.openmm_torchforce import SidecarRunner
    d = C.outdir(BASE, "snapshot")
    pa, mt, ctx = C.setup(ref["cfg"])
    seen = {}

    class R(SidecarRunner):
        gate = threading.Event()

        def _write_checkpoint(self, step, name, data, text, *rest):  # 2026-11-27: C2 adds arrays
            if step == 300:
                assert self.gate.wait(60)
            super()._write_checkpoint(step, name, data, text, *rest)

        def _checkpoint(self, step):
            super()._checkpoint(step)
            if step != 300:
                return
            # the writer is held: change what _extra_state reads, release, wait for the file, restore
            sentinel = {"message": "SENTINEL"}
            self.client.pending.append(sentinel)
            old0 = self.metad.values[0]
            self.metad.values[0] = 12345.0
            self.version += 1000
            self.gate.set()
            self._join_writer()
            self.client.pending.remove(sentinel)
            self.metad.values[0] = old0
            self.version -= 1000
            st = json.load(open(os.path.join(self.outdir, "state.json")))
            seen.update(step=st["step"], version=st["version"], table0=st["sidecar"]["tables"]["mtd"][0],
                        sentinel=any(m.get("message") == "SENTINEL" for m in st["sidecar"]["pending"]))

    C.runner(R, ctx, pa, mt, d, ref["cfg"]).run(C.TOTAL)
    print(f"\n  state.json of 300 after mutating the runner while the write was held: {seen}")
    assert seen["step"] == 300 and seen["version"] < 1000 and seen["table0"] != 12345.0 and not seen["sentinel"]
    _check(ref, d, C.final(ctx), "run with the held writer")
