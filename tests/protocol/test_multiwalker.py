"""One Sidecar shared by several walkers (decision D2; sidecar/multi.py), with fake MDs in threads (no GPU, no torch).

Each walker thread drives its own SidecarClient like a strict MD: samples every N steps, waits for RESULT at update
boundaries, CHECKPOINT every 40 steps and waits for DONE. Checks (exact: same samples in the same rounds -> the same
float64 state):
  1. the hills (and the tables every walker receives) equal MetaDMethod.on_round run in-process on the same samples
     (rounds in walker order, as PLUMED WALKERS_MPI; tests/metad compares on_round with PLUMED itself);
  2. the Sidecar is killed after step 130 and relaunched: every walker resyncs (HELLO barrier, newest state), and
     the hills are identical to 1;
  3. walker 1 loses RESULT 140 on its way: it re-attaches alone (no rollback of the shared state), its outbox is
     re-sent, and the hills are identical to 1;
  4. a walker whose MD restarted behind the shared state is refused (STATE_CONFLICT) instead of corrupting it.
"""


import json
import os
import shutil
import threading

import numpy as np

import pytest

from conftest import OUT

pytestmark = [pytest.mark.cpu, pytest.mark.crash]
NW, N, STRIDE, TOTAL, CK = 3, 10, 2, 200, 40
BASE = os.path.join(OUT, "protocol_mw")


def _cfg():
    from om_sampling.spec import config_from_dict
    return config_from_dict({
        "cvs": [{"name": "phi", "kind": "torsion", "atoms": [0, 1, 2, 3]},
                {"name": "psi", "kind": "torsion", "atoms": [1, 2, 3, 4]}],
        "biases": [{"name": "mtd", "kind": "metad", "cvs": ["phi", "psi"], "sigma": [0.35, 0.3], "height": 1.2,
                    "pace": N * STRIDE, "biasfactor": 6.0, "temperature": 300.0, "grid_min": ["-pi", "-pi"],
                    "grid_max": ["pi", "pi"], "grid_bin": [60, 50]}],
        "sidecar": {"method": "metad", "update_stride": STRIDE, "walkers": NW}})


def _cv(w, step):
    import math
    a = ((step * 0.37 + w * 1.3) % (2 * math.pi)) - math.pi
    b = ((step * 0.11 - w * 0.7) % (2 * math.pi)) - math.pi
    return [a, b]


def _upd(step):
    return step == 0 or (step // N) % STRIDE == 0


def _client(ep, w, cfg, logs, mode="strict", shape=None):
    from om_sampling.runtime.sidecar_client import SidecarClient
    return SidecarClient(ep, "mw", w, cv_names=["phi", "psi"], segment_steps=N, update_stride=STRIDE, method="metad",
                         biases=[b.to_dict() for b in cfg.biases], process=None, log=logs.append, poll_s=0.1,
                         mode=mode, shape=shape)


def _walker(c, w, start, upto, hook, errors, mode="strict"):
    from om_sampling.transport import protocol as P
    try:
        for s in range(start, upto + 1, N):
            c.send(P.CV_SAMPLE, s, sim_time_ps=s * 0.002, bias_version_used=0, cv=_cv(w, s), cv_units=["rad", "rad"],
                   initial=s == 0, update=_upd(s))
            if hook:
                hook(w, s)
            if _upd(s) and mode == "strict":
                c.wait(lambda: s in c.results, f"RESULT {s}", want=("result", s))
            if s and s % CK == 0:  # (several walkers: async checkpoints wait too)
                c.send(P.CHECKPOINT, s)
                c.wait(lambda: s in c.done, f"DONE {s}", want=("done", s))
    except BaseException as e:  # noqa: BLE001 -- reported by the test
        errors.append((w, repr(e)))


def _run(name, hook=None, start_hook=None, mode="strict"):
    from om_sampling.sidecar.process import SidecarProcess
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    cfg = _cfg()
    out = os.path.join(BASE, name)
    shutil.rmtree(out, ignore_errors=True)
    remove_workdir(default_workdir(out))
    ep = f"ipc://@om_es_test/mw/{name}/{os.getpid()}"
    proc = SidecarProcess(cfg, out, ep, run_id="mw")
    proc.launch()
    logs = []
    clients = [_client(ep, w, cfg, logs, mode) for w in range(NW)]
    errors = []
    opened = [threading.Thread(target=c.open) for c in clients]  # the HELLO barrier needs every walker
    for t in opened:
        t.start()
    for t in opened:
        t.join(60)
    if start_hook:
        start_hook(proc, clients)
    ts = [threading.Thread(target=_walker, args=(c, w, 0, TOTAL, hook, errors, mode)) for w, c in enumerate(clients)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    assert not errors and not any(t.is_alive() for t in ts), (errors, logs[-10:])
    tables = {w: c.results[max(c.results)]["parameters"]["mtd"] for w, c in enumerate(clients) if c.results}
    for c in clients:
        c.bye()
    proc.stop()
    for c in clients:
        c.close()
    hills = [json.loads(l) for l in open(os.path.join(out, "hills.jsonl"))]
    return out, proc, clients, hills, tables, logs


def _expected():
    from om_sampling.sidecar.methods.metad import MetaDMethod
    m = MetaDMethod(_cfg(), {})
    for s in range(0, TOTAL + 1, N):
        if _upd(s):
            m.on_round([{"step": s, "sim_time_ps": s * 0.002, "cv": _cv(w, s), "update": True, "initial": s == 0,
                         "walker_id": w} for w in range(NW)], rescale=True)
    return [(h[0], h[2], h[3], h[4]) for h in m.hills], m.grid.table_values()


def _key(hills):
    return [(h["step"], h["center"], h["height"], h["walker"]) for h in hills]


@pytest.fixture(scope="module")
def expected():
    return _expected()


def test_rounds_equal_reference(expected):
    hills_ref, table_ref = expected
    out, proc, clients, hills, tables, _ = _run("plain")
    print(f"\n  {NW} walkers, {len(hills)} hills in {len(hills) // NW} rounds: identical to on_round in-process: "
          f"{_key(hills) == hills_ref}; every walker's last table identical: "
          f"{all(np.array_equal(t, table_ref) for t in tables.values())}")
    assert _key(hills) == hills_ref and all(np.array_equal(t, table_ref) for t in tables.values())
    assert [h["walker"] for h in hills] == list(range(NW)) * (len(hills) // NW)


def test_sidecar_relaunch(expected):
    import signal

    def hook(w, s):
        if w == 0 and s == 130:
            hook.proc.signal(signal.SIGKILL)
            hook.proc.wait()
            hook.proc.launch()

    def start_hook(proc, clients):
        hook.proc = proc
    out, proc, clients, hills, tables, logs = _run("relaunch", hook, start_hook)
    resyncs = [c.resyncs for c in clients]
    print(f"\n  sidecar killed at 130 and relaunched: resyncs per walker {resyncs}, incarnations "
          f"{[c.incarnation for c in clients]}; hills identical: {_key(hills) == expected[0]}")
    assert _key(hills) == expected[0] and resyncs == [1] * NW and all(c.incarnation == 2 for c in clients)


def test_lost_result_reattach(expected):
    from om_sampling.transport import protocol as P
    dropped = []

    def start_hook(proc, clients):
        c = clients[1]
        real = c._handle

        def handle(m):
            if m["message"] == P.RESULT and m["step"] == 140 and not dropped:
                dropped.append(140)
                return
            real(m)
        c._handle = handle
    out, proc, clients, hills, tables, logs = _run("reattach", start_hook=start_hook)
    resyncs = [c.resyncs for c in clients]
    print(f"\n  walker 1 lost RESULT 140: resyncs per walker {resyncs} (re-attach, no rollback); hills identical: "
          f"{_key(hills) == expected[0]}")
    assert dropped == [140] and resyncs == [0, 1, 0] and _key(hills) == expected[0]
    assert "re-attached" in open(os.path.join(out, "sidecar.log")).read()


def test_walker_behind_refused():
    """After a run with checkpoints, a fresh Sidecar gets HELLOs where walker 2's MD is behind the newest state."""
    from om_sampling.runtime.sidecar_client import SidecarError
    from om_sampling.sidecar.process import SidecarProcess
    cfg = _cfg()
    out, proc, clients, hills, tables, logs = _run("behind_base")
    state = clients[0].sc_state
    ep = f"ipc://@om_es_test/mw/behind/{os.getpid()}"
    p2 = SidecarProcess(cfg, out, ep, run_id="mw")
    p2.launch()
    cs = [_client(ep, w, cfg, []) for w in range(NW)]
    errs = []

    def go(w):
        seq = state["seq"][str(w)]
        try:
            cs[w].open(state["step"], seq, seq - 5 if w == 2 else seq, (), resume_state=state)
        except SidecarError as e:
            errs.append((w, str(e)))
    ts = [threading.Thread(target=go, args=(w,)) for w in range(NW)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    p2.kill()
    for c in cs:
        c.close()
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    remove_workdir(default_workdir(out))
    print(f"\n  walker 2 restarts behind the shared state: {len(errs)} walkers got STATE_CONFLICT")
    assert len(errs) == NW and all("STATE_CONFLICT" in e for _, e in errs)


def test_async_relaunch():
    """async, several walkers: after a relaunch the replayed deposition order differs from the original (arrival
    order); that must not be a 'state conflict' (review P1-2), and every walker's hill is deposited exactly once."""
    import signal

    def hook(w, s):
        if w == 0 and s == 130:
            hook.proc.signal(signal.SIGKILL)
            hook.proc.wait()
            hook.proc.launch()

    def start_hook(proc, clients):
        hook.proc = proc
    out, proc, clients, hills, tables, logs = _run("async_relaunch", hook, start_hook, mode="async")
    keys = sorted((h["step"], h["walker"]) for h in hills)
    want = sorted((s, w) for s in range(0, TOTAL + 1, N) if _upd(s) and s for w in range(NW))
    print(f"\n  async relaunch at 130: resyncs {[c.resyncs for c in clients]}; every (step, walker) hill once: {keys == want}")
    assert keys == want and all(c.incarnation == 2 for c in clients)


def test_reattach_behind_refused_and_shape_mismatch():
    from om_sampling.runtime.sidecar_client import SidecarError
    from om_sampling.sidecar.process import SidecarProcess
    from om_sampling.sidecar.state_store import default_workdir, remove_workdir
    from om_sampling.transport import protocol as P
    cfg = _cfg()
    out = os.path.join(BASE, "refuse")
    shutil.rmtree(out, ignore_errors=True)
    ep = f"ipc://@om_es_test/mw/refuse/{os.getpid()}"
    proc = SidecarProcess(cfg, out, ep, run_id="mw")
    proc.launch()
    shape = {"checkpoint_every": 4, "start_step": 0, "total_steps": TOTAL}
    cs = [_client(ep, w, cfg, [], shape=dict(shape, checkpoint_every=5) if w == 2 else shape) for w in range(NW)]
    errs = {}

    def go(w):
        try:
            cs[w].wait_timeout_s = 5.0
            cs[w].open()
        except SidecarError as e:
            errs[w] = str(e)
    ts = [threading.Thread(target=go, args=(w,)) for w in range(NW)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    assert len(errs) == NW and all("CONFIG_MISMATCH" in e for e in errs.values()), errs  # every walker refused
    # all again with the same layout: the gather completes
    for c in cs:
        c.close()
    cs = [_client(ep, w, cfg, [], shape=shape) for w in range(NW)]
    ts = [threading.Thread(target=c.open) for c in cs]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    for s in (0, 10):
        for w, c in enumerate(cs):
            c.send(P.CV_SAMPLE, s, sim_time_ps=0.0, bias_version_used=0, cv=_cv(w, s), cv_units=["rad", "rad"],
                   initial=s == 0, update=_upd(s))
    cs[0].wait(lambda: 0 in cs[0].results, "RESULT 0")
    cs[1].seq -= 1  # its MD 'restarted' one message behind what the Sidecar already processed
    cs[1]._resync("test: behind")
    with pytest.raises(SidecarError, match="STATE_CONFLICT"):
        cs[1].wait(lambda: False, "re-attach of a walker behind")
    proc.kill()
    for c in cs:
        c.close()
    remove_workdir(default_workdir(out))
    print(f"\n  layout mismatch -> CONFIG_MISMATCH for every walker; a re-attaching walker behind the processed seq -> "
          "STATE_CONFLICT")
